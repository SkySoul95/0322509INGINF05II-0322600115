import argparse
import torch
from ner.model import Tagger
from ner.data import TAGS
from ner.metrics import spans

def main():
    p=argparse.ArgumentParser(); p.add_argument('checkpoint'); p.add_argument('tokens',nargs='+'); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True); v=ck['vocab']; m=Tagger(len(v)); m.load_state_dict(ck['state']); m.eval()
    if ck['dataset']!='CoNLL-2003': print('ATTENZIONE: modello di solo collaudo sintetico')
    ids=m.decode(torch.tensor([[v.get(w,1) for w in a.tokens]]))[0]
    for word,tag in zip(a.tokens,ids): print(f'{word}\t{TAGS[tag]}')
    for start,end,kind in sorted(spans(ids)): print(kind, ' '.join(a.tokens[start:end]))
if __name__=='__main__': main()
