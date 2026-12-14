from .data import TAGS

def spans(ids):
    # Converto BIO in intervalli esatti; un I incoerente apre una nuova entità.
    result=set(); start=None; kind=None
    for i,idx in enumerate([*ids,0]):
        tag=TAGS[idx]; prefix,_,typ=tag.partition('-')
        if start is not None and (prefix!='I' or typ!=kind):
            result.add((start,i,kind)); start=None
        if prefix!='O' and start is None: start=i; kind=typ
    return result

def counts(pred,gold):
    p,g=spans(pred),spans(gold)
    return len(p&g),len(p),len(g)

def scores(tp,p,g):
    precision=tp/p if p else 0.; recall=tp/g if g else 0.
    return {'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0.}
