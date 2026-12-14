"""F1 micro: un'entità è corretta se coincidono tipo e confini."""

from .data import TAGS


def spans(ids):
    """Traduce BIO in intervalli (inizio incluso, fine esclusa, tipo)."""
    entities = set()
    start = None
    kind = None
    # La O finale chiude anche un'entità che arriva all'ultima parola.
    for position, tag_id in enumerate([*ids, 0]):
        prefix, _, entity_type = TAGS[tag_id].partition('-')
        if start is not None and (prefix != 'I' or entity_type != kind):
            entities.add((start, position, kind))
            start = None
        # Una I senza una B compatibile viene trattata come una nuova entità.
        if prefix != 'O' and start is None:
            start = position
            kind = entity_type
    return entities


def counts(predicted, gold):
    """Restituisce entità corrette, predette e attese, sommabili fra processi."""
    predicted_entities = spans(predicted)
    gold_entities = spans(gold)
    return (
        len(predicted_entities & gold_entities),
        len(predicted_entities),
        len(gold_entities),
    )


def scores(correct, predicted, gold):
    """Calcola le metriche dai conteggi globali, gestendo i denominatori nulli."""
    precision = correct / predicted if predicted else 0.0
    recall = correct / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1}
