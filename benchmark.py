import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('single'); p.add_argument('distributed'); a=p.parse_args()
x,y=[json.loads(Path(f).read_text()) for f in (a.single,a.distributed)]
for key in ('dataset','revision','split_sizes','seed','global_batch','epochs','used_train_per_epoch','device','platform','torch'):
    if x[key]!=y[key]: raise ValueError(f'Confronto non omogeneo: {key}')
if x['world_size']!=1 or y['world_size']<2: raise ValueError('Attesi baseline a un rank e run distribuito')
if x['threads_per_rank']!=y['threads_per_rank']*y['world_size']: raise ValueError('Budget thread diverso')
s=x['training_validation_seconds']/y['training_validation_seconds']; print(json.dumps({'dataset':x['dataset'],'speedup':s,'efficiency':s/y['world_size'],'single_seconds':x['training_validation_seconds'],'distributed_seconds':y['training_validation_seconds'],'single_f1':x['test']['f1'],'distributed_f1':y['test']['f1']},indent=2))
