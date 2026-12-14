"""BiLSTM per i punteggi delle etichette e CRF per le dipendenze fra etichette."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Tagger(nn.Module):
    def __init__(self, vocab_size, dim=64, hidden=64, tags=9):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.lstm = nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.output = nn.Linear(2 * hidden, tags)
        # transitions[precedente, successiva] misura il legame fra due etichette.
        self.transitions = nn.Parameter(torch.zeros(tags, tags))
        self.start = nn.Parameter(torch.zeros(tags))
        self.end = nn.Parameter(torch.zeros(tags))

    def emissions(self, words):
        """Calcola un punteggio per ogni coppia parola-etichetta."""
        lengths = words.ne(0).sum(1).cpu()
        # Il packing evita che il padding influenzi la ricorrenza all'indietro.
        packed = pack_padded_sequence(
            self.embedding(words), lengths, batch_first=True, enforce_sorted=False,
        )
        hidden, _ = self.lstm(packed)
        hidden, _ = pad_packed_sequence(
            hidden, batch_first=True, total_length=words.shape[1],
        )
        return self.output(hidden)

    def forward(self, words, tags):
        """Restituisce la log-verosimiglianza negativa media della CRF."""
        emissions = self.emissions(words)
        mask = tags.ne(-1)
        tags = tags.clamp_min(0)  # Sostituisce -1 prima di usarlo come indice.

        # alpha somma i cammini possibili; score segue la sequenza annotata.
        alpha = self.start + emissions[:, 0]
        score = self.start[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, 0, None]).squeeze(1)
        for step in range(1, emissions.shape[1]):
            candidates = alpha.unsqueeze(2) + self.transitions.unsqueeze(0)
            next_alpha = torch.logsumexp(candidates, dim=1) + emissions[:, step]
            alpha = torch.where(mask[:, step, None], next_alpha, alpha)
            transition = self.transitions[tags[:, step - 1], tags[:, step]]
            emission = emissions[:, step].gather(1, tags[:, step, None]).squeeze(1)
            score = score + (transition + emission) * mask[:, step]

        last_tags = tags.gather(1, (mask.sum(1) - 1).unsqueeze(1)).squeeze(1)
        log_partition = torch.logsumexp(alpha + self.end, dim=1)
        return (log_partition - score - self.end[last_tags]).mean()

    @torch.no_grad()
    def decode(self, words):
        """Ricostruisce con Viterbi la sequenza di etichette più probabile."""
        emissions = self.emissions(words)
        predictions = []
        for row, length in zip(emissions, words.ne(0).sum(1).tolist()):
            values = self.start + row[0]
            backpointers = []
            for step in range(1, length):
                best, previous = (values[:, None] + self.transitions).max(0)
                values = best + row[step]
                backpointers.append(previous)

            # Risalgo dall'etichetta finale migliore fino alla prima parola.
            path = [int((values + self.end).argmax())]
            for previous in reversed(backpointers):
                path.append(int(previous[path[-1]]))
            predictions.append(path[::-1])
        return predictions
