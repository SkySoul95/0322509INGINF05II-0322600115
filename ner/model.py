import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

class Tagger(nn.Module):
    def __init__(self, vocab_size, dim=64, hidden=64, tags=9):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,dim,padding_idx=0)
        self.lstm=nn.LSTM(dim,hidden,batch_first=True,bidirectional=True)
        self.output=nn.Linear(2*hidden,tags)
        self.transitions=nn.Parameter(torch.zeros(tags,tags))
        self.start=nn.Parameter(torch.zeros(tags))
        self.end=nn.Parameter(torch.zeros(tags))
    def emissions(self,x):
        # Escludo il padding anche dalla ricorrenza all'indietro.
        packed=pack_padded_sequence(self.embedding(x),x.ne(0).sum(1).cpu(),batch_first=True,enforce_sorted=False)
        h,_=self.lstm(packed)
        h,_=pad_packed_sequence(h,batch_first=True,total_length=x.shape[1])
        return self.output(h)
    def forward(self,x,y):
        e=self.emissions(x); mask=y.ne(-1); y=y.clamp_min(0)
        # Calcolo la log-partizione CRF e il punteggio della sequenza osservata.
        alpha=self.start+e[:,0]; score=self.start[y[:,0]]+e[:,0].gather(1,y[:,0,None]).squeeze(1)
        for t in range(1,e.shape[1]):
            nxt=torch.logsumexp(alpha.unsqueeze(2)+self.transitions.unsqueeze(0),dim=1)+e[:,t]
            alpha=torch.where(mask[:,t,None],nxt,alpha)
            term=self.transitions[y[:,t-1],y[:,t]]+e[:,t].gather(1,y[:,t,None]).squeeze(1)
            score=score+term*mask[:,t]
        last=y.gather(1,(mask.sum(1)-1).unsqueeze(1)).squeeze(1)
        return (torch.logsumexp(alpha+self.end,dim=1)-score-self.end[last]).mean()
    @torch.no_grad()
    def decode(self,x):
        e=self.emissions(x); out=[]
        for row,length in zip(e,x.ne(0).sum(1).tolist()):
            val=self.start+row[0]; back=[]
            for t in range(1,length):
                best,idx=(val[:,None]+self.transitions).max(0); val=best+row[t]; back.append(idx)
            path=[int((val+self.end).argmax())]
            for idx in reversed(back): path.append(int(idx[path[-1]]))
            out.append(path[::-1])
        return out
