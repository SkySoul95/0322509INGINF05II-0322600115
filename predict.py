"""Riconoscimento delle entità in una frase già suddivisa in parole."""

import argparse

import torch

from ner.data import TAGS
from ner.metrics import spans
from ner.model import Tagger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('tokens', nargs='+', help='parole e punteggiatura separate da spazi')
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    vocab = checkpoint['vocab']
    model = Tagger(len(vocab))
    model.load_state_dict(checkpoint['state'])
    model.eval()

    # Uso lo stesso vocabolario del training, senza aggiungere parole nuove.
    words = torch.tensor([[vocab.get(word, 1) for word in args.tokens]])
    predicted = model.decode(words)[0]
    for word, tag in zip(args.tokens, predicted):
        print(f'{word}\t{TAGS[tag]}')
    for start, end, kind in sorted(spans(predicted)):
        print(kind, ' '.join(args.tokens[start:end]))


if __name__ == '__main__':
    main()
