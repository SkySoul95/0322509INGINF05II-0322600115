"""Addestramento BiLSTM-CRF, su un processo oppure con PyTorch DDP."""

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from ner.data import REV, collate, encode, load_data, vocabulary
from ner.metrics import counts, scores
from ner.model import Tagger


@torch.no_grad()
def evaluate(model, rows, batch, device, rank, world):
    """Aggrega i conteggi delle entità prima di calcolare la F1 globale."""
    model.eval()
    total = torch.zeros(3, dtype=torch.long, device=device)
    # Ogni rank valuta frasi distinte, senza duplicazioni o scarti in coda.
    loader = DataLoader(rows[rank::world], batch_size=batch, collate_fn=collate)
    for words, tags in loader:
        predictions = model.decode(words.to(device))
        for predicted, gold in zip(predictions, tags.tolist()):
            gold = [tag for tag in gold if tag != -1]
            total += torch.tensor(counts(predicted, gold), device=device)
    if world > 1:
        dist.all_reduce(total)
    return scores(*total.tolist())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=32, help='batch globale fra tutti i processi')
    parser.add_argument('--threads', type=int, default=2, help='thread PyTorch per processo')
    parser.add_argument('--prep-workers', type=int, default=2)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out', default='results/full')
    args = parser.parse_args()
    world = int(os.getenv('WORLD_SIZE', '1'))
    if min(args.epochs, args.batch, args.prep_workers, args.threads) < 1:
        parser.error('Epoche, batch, worker e thread devono essere positivi')
    if args.batch % world:
        parser.error('Il batch globale deve essere divisibile per il numero di processi')
    return args


def main():
    args = parse_args()
    # torchrun assegna un rank globale e un indice locale a ciascun processo.
    rank = int(os.getenv('RANK', '0'))
    world = int(os.getenv('WORLD_SIZE', '1'))
    local_rank = int(os.getenv('LOCAL_RANK', '0'))
    torch.set_num_threads(args.threads)
    random.seed(42)
    torch.manual_seed(42)

    device = torch.device('cuda', local_rank) if args.device == 'cuda' else torch.device('cpu')
    if args.device == 'cuda':
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(42)
    if world > 1:
        backend = 'nccl' if args.device == 'cuda' and os.name != 'nt' else 'gloo'
        dist.init_process_group(backend)

    try:
        raw = load_data()
        vocab = vocabulary(raw[0])
        train_rows, validation_rows, test_rows = [
            encode(split, vocab, args.prep_workers) for split in raw
        ]
        model = Tagger(len(vocab)).to(device)
        net = model
        if world > 1:
            net = DistributedDataParallel(
                model, device_ids=[local_rank] if args.device == 'cuda' else None,
            )

        # Stesso batch globale per confrontare uno e più processi.
        # drop_last assicura lo stesso numero di batch completi a ciascun rank.
        sampler = DistributedSampler(
            train_rows, num_replicas=world, rank=rank, shuffle=True, seed=42, drop_last=True,
        )
        local_batch = args.batch // world
        loader = DataLoader(
            train_rows, batch_size=local_batch, sampler=sampler,
            collate_fn=collate, drop_last=True,
        )
        if not len(loader):
            raise ValueError('Il batch è troppo grande per il training disponibile')

        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
        best_f1 = -1.0
        best_state = None
        history = []
        # Il tempo esclude download, preprocessing, inizializzazione e test finale.
        if world > 1:
            dist.barrier()
        begin = time.perf_counter()
        for epoch in range(args.epochs):
            sampler.set_epoch(epoch)
            net.train()
            loss_sum = torch.zeros(2, device=device)
            tick = time.perf_counter()
            for words, tags in loader:
                optimizer.zero_grad()
                loss = net(words.to(device), tags.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimizer.step()
                loss_sum += torch.tensor([loss.item(), 1.0], device=device)

            if world > 1:
                dist.all_reduce(loss_sum)
            validation = evaluate(model, validation_rows, local_batch, device, rank, world)
            entry = {
                'epoch': epoch + 1,
                'loss': float(loss_sum[0] / loss_sum[1]),
                'validation': validation,
                'seconds': time.perf_counter() - tick,
            }
            history.append(entry)
            if rank == 0:
                print(json.dumps(entry), flush=True)
            if validation['f1'] > best_f1:
                best_f1 = validation['f1']
                # La copia su CPU non cambia quando prosegue l'addestramento.
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }

        if world > 1:
            dist.barrier()
        elapsed = time.perf_counter() - begin
        # Il test viene consultato solo dopo la scelta del checkpoint su validation.
        model.load_state_dict(best_state)
        test = evaluate(model, test_rows, local_batch, device, rank, world)
        if rank == 0:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            result = {
                'dataset': 'CoNLL-2003',
                'revision': REV,
                'seed': 42,
                'world_size': world,
                'split_sizes': [len(train_rows), len(validation_rows), len(test_rows)],
                'parameters': sum(parameter.numel() for parameter in model.parameters()),
                'global_batch': args.batch,
                'threads_per_rank': args.threads,
                'device': str(device),
                'platform': platform.platform(),
                'torch': str(torch.__version__),
                'epochs': args.epochs,
                'used_train_per_epoch': len(loader) * args.batch,
                'training_validation_seconds': elapsed,
                'history': history,
                'test': test,
            }
            (out / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            torch.save(
                {'state': best_state, 'vocab': vocab, 'dataset': result['dataset']},
                out / 'model.pt',
            )
            print(json.dumps(test), flush=True)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
