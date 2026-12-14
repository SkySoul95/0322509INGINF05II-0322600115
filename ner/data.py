"""Caricamento di CoNLL-2003 e preparazione delle frasi per il modello."""

import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import torch
from torch.nn.utils.rnn import pad_sequence

TAGS = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'B-MISC', 'I-MISC']
REPO = 'eriktks/conll2003'
REV = 'ce85b39f9dd99f552d0739d456814e95fb6a39b0'


def load_data():
    """Restituisce train, validation e test con gli stessi ID di TAGS."""
    from datasets import load_dataset

    # La versione Parquet evita lo script legacy, non supportato da datasets 4.
    files = {
        split: f'hf://datasets/{REPO}@{REV}/conll2003/{split}/0000.parquet'
        for split in ('train', 'validation', 'test')
    }
    dataset = load_dataset('parquet', data_files=files)
    names = dataset['train'].features['ner_tags'].feature.names
    # Gli ID del corpus potrebbero avere un ordine diverso da quello del modello.
    tag_ids = [TAGS.index(name) for name in names]
    splits = []
    for split in ('train', 'validation', 'test'):
        rows = [
            (row['tokens'], [tag_ids[tag] for tag in row['ner_tags']])
            for row in dataset[split]
        ]
        splits.append(rows)
    return splits


def vocabulary(rows):
    """Costruisce il vocabolario sul solo training, escludendo le parole rare."""
    counts = Counter(word for words, _ in rows for word in words)
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word, count in sorted(counts.items()):
        if count >= 2 and word not in vocab:
            vocab[word] = len(vocab)
    return vocab


def encode_shard(args):
    """Converte una partizione in ID; le parole sconosciute hanno ID 1."""
    rows, vocab = args
    return [([vocab.get(word, 1) for word in words], tags) for words, tags in rows]


def encode(rows, vocab, workers):
    """Applica fan-out/fan-in mantenendo l'ordine iniziale delle frasi."""
    if workers == 1:
        return encode_shard((rows, vocab))

    chunks = [
        rows[i * len(rows) // workers:(i + 1) * len(rows) // workers]
        for i in range(workers)
    ]
    # spawn funziona anche su Windows e non eredita lo stato di PyTorch.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        parts = pool.map(encode_shard, [(chunk, vocab) for chunk in chunks])
        return [row for part in parts for row in part]


def collate(rows):
    """Allinea le lunghezze nel batch: 0 per le parole, -1 per le etichette."""
    words = [torch.tensor(word_ids) for word_ids, _ in rows]
    tags = [torch.tensor(tag_ids) for _, tag_ids in rows]
    return (
        pad_sequence(words, batch_first=True),
        pad_sequence(tags, batch_first=True, padding_value=-1),
    )
