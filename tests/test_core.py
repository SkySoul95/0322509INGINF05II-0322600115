"""Controlli sui passaggi che possono alterare i risultati del modello."""

import unittest

import torch

from ner.data import collate, encode, vocabulary
from ner.metrics import counts, scores, spans
from ner.model import Tagger


class CoreTests(unittest.TestCase):
    def test_spans(self):
        # I confini sono esatti; una I isolata viene trattata come una B.
        self.assertEqual(spans([1, 2, 0, 5]), {(0, 2, 'PER'), (3, 4, 'LOC')})
        self.assertEqual(spans([2, 4, 0]), {(0, 1, 'PER'), (1, 2, 'ORG')})
        self.assertEqual(scores(*counts([1, 2], [1, 2]))['f1'], 1)
        self.assertEqual(scores(0, 0, 0)['f1'], 0)

    def test_padding_and_gradient(self):
        words, tags = collate([([2, 3], [1, 0]), ([4], [5])])
        model = Tagger(5)
        loss = model(words, tags)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.transitions.grad)
        self.assertEqual(list(map(len, model.decode(words))), [2, 1])
        # Il padding del batch non deve cambiare il punteggio della frase corta.
        single_loss = model(words[1:, :1], tags[1:, :1])
        padded_loss = model(words[1:], tags[1:])
        torch.testing.assert_close(single_loss, padded_loss)

    def test_parallel_encoding(self):
        rows = [(['a', 'b'], [0, 1]), (['a'], [0])]
        vocab = vocabulary(rows)
        self.assertNotIn('b', vocab)
        self.assertEqual(encode(rows, vocab, 1), encode(rows, vocab, 2))


if __name__ == '__main__':
    unittest.main()
