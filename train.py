import argparse,json,os,random,time,platform
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from ner.data import load_data,vocabulary,encode,collate,REV
from ner.model import Tagger
from ner.metrics import counts,scores

@torch.no_grad()
def evaluate(model,rows,batch,device,rank,world):
    model.eval(); total=torch.zeros(3,dtype=torch.long,device=device)
    # Non duplico esempi in validazione/test: ogni rank valuta una porzione distinta.
    for x,y in DataLoader(rows[rank::world],batch_size=batch,collate_fn=collate):
        for pred,gold in zip(model.decode(x.to(device)),y.tolist()):
            total+=torch.tensor(counts(pred,[t for t in gold if t!=-1]),device=device)
    if world>1: dist.all_reduce(total)
    return scores(*total.tolist())

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=10); p.add_argument('--batch',type=int,default=32,help='batch globale'); p.add_argument('--threads',type=int,default=2); p.add_argument('--prep-workers',type=int,default=2); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--smoke',action='store_true'); p.add_argument('--out',default='results/full'); args=p.parse_args()
    rank=int(os.getenv('RANK','0')); world=int(os.getenv('WORLD_SIZE','1')); local=int(os.getenv('LOCAL_RANK','0'))
    if args.batch%world or args.epochs<1 or args.batch<1 or args.prep_workers<1 or args.threads<1: p.error('Parametri non validi: batch globale divisibile per world size')
    torch.set_num_threads(args.threads); random.seed(42); torch.manual_seed(42)
    device=torch.device('cuda',local) if args.device=='cuda' else torch.device('cpu')
    if args.device=='cuda': torch.cuda.set_device(device); torch.cuda.manual_seed_all(42)
    if world>1: dist.init_process_group('nccl' if args.device=='cuda' and os.name!='nt' else 'gloo')
    try:
        raw=load_data(args.smoke); vocab=vocabulary(raw[0]); rows=[encode(r,vocab,args.prep_workers) for r in raw]
        model=Tagger(len(vocab)).to(device); net=DistributedDataParallel(model,device_ids=[local] if args.device=='cuda' else None) if world>1 else model
        # Uso lo stesso batch globale e lo stesso numero di aggiornamenti nel confronto.
        sampler=DistributedSampler(rows[0],num_replicas=world,rank=rank,shuffle=True,seed=42,drop_last=True)
        loader=DataLoader(rows[0],batch_size=args.batch//world,sampler=sampler,collate_fn=collate,drop_last=True)
        if not len(loader): raise ValueError('Batch troppo grande')
        opt=torch.optim.AdamW(net.parameters(),lr=.003); best=-1.; history=[]; state=None
        if world>1: dist.barrier()
        begin=time.perf_counter()
        for epoch in range(args.epochs):
            sampler.set_epoch(epoch); net.train(); loss_sum=torch.zeros(2,device=device); tick=time.perf_counter()
            for x,y in loader:
                opt.zero_grad(); loss=net(x.to(device),y.to(device)); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5.); opt.step(); loss_sum+=torch.tensor([loss.item(),1.],device=device)
            if world>1: dist.all_reduce(loss_sum)
            val=evaluate(model,rows[1],args.batch//world,device,rank,world)
            entry={'epoch':epoch+1,'loss':float(loss_sum[0]/loss_sum[1]),'validation':val,'seconds':time.perf_counter()-tick}
            history.append(entry)
            if rank==0: print(json.dumps(entry),flush=True)
            if val['f1']>best:
                best=val['f1']; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if world>1: dist.barrier()
        elapsed=time.perf_counter()-begin
        model.load_state_dict(state); test=evaluate(model,rows[2],args.batch//world,device,rank,world)
        if rank==0:
            out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
            result={'dataset':'synthetic smoke only' if args.smoke else 'CoNLL-2003','revision':None if args.smoke else REV,'seed':42,'world_size':world,'split_sizes':list(map(len,rows)),'parameters':sum(p.numel() for p in model.parameters()),'global_batch':args.batch,'threads_per_rank':args.threads,'device':str(device),'platform':platform.platform(),'torch':str(torch.__version__),'epochs':args.epochs,'used_train_per_epoch':len(loader)*args.batch,'training_validation_seconds':elapsed,'history':history,'test':test}
            (out/'metrics.json').write_text(json.dumps(result,indent=2)); torch.save({'state':state,'vocab':vocab,'dataset':result['dataset']},out/'model.pt'); print(json.dumps(test),flush=True)
    finally:
        if world>1: dist.destroy_process_group()
if __name__=='__main__': main()
