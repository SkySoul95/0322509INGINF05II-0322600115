"""Confronto dei tempi di training a parità di dati e budget di thread."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('single', help='metrics.json del training con un processo')
    parser.add_argument('distributed', help='metrics.json del training distribuito')
    args = parser.parse_args()
    single, distributed = [
        json.loads(Path(path).read_text(encoding='utf-8'))
        for path in (args.single, args.distributed)
    ]

    # Lo speedup ha senso solo se il lavoro svolto e l'ambiente sono confrontabili.
    comparable = (
        'dataset', 'revision', 'split_sizes', 'seed', 'global_batch', 'epochs',
        'used_train_per_epoch', 'device', 'platform', 'torch',
    )
    for key in comparable:
        if single[key] != distributed[key]:
            raise ValueError(f'Confronto non omogeneo: {key}')
    processes = distributed['world_size']
    if single['world_size'] != 1 or processes < 2:
        raise ValueError('Attesi un training con un processo e uno distribuito')
    if single['threads_per_rank'] != distributed['threads_per_rank'] * processes:
        raise ValueError('Il budget totale di thread deve essere uguale')

    single_time = single['training_validation_seconds']
    distributed_time = distributed['training_validation_seconds']
    if single_time <= 0 or distributed_time <= 0:
        raise ValueError('I tempi devono essere positivi')
    speedup = single_time / distributed_time
    print(json.dumps({
        'dataset': single['dataset'],
        'speedup': speedup,
        'efficiency': speedup / processes,
        'single_seconds': single_time,
        'distributed_seconds': distributed_time,
        'single_f1': single['test']['f1'],
        'distributed_f1': distributed['test']['f1'],
    }, indent=2))


if __name__ == '__main__':
    main()
