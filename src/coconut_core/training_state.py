"""Epoch-boundary resume, accumulation and durable history for torchvision."""
import csv
import random
import time
import numpy as np
import torch
from .baseline_runtime import save_checkpoint


def rng_state():
    s=np.random.get_state()
    return {'python':random.getstate(),'numpy':(s[0],s[1].tolist(),s[2],s[3],s[4]),
            'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(s):
    random.setstate(s['python'])
    n=s['numpy']; np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(s['torch'].cpu())
    if s['cuda'] and torch.cuda.is_available():
        if len(s['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA device count differs from checkpoint')
        torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])


def write_history(path,rows):
    if not rows: return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


class EpochState:
    def __init__(self,model,opt,scaler,c,out,name,resume,device):
        self.model,self.opt,self.scaler=model,opt,scaler
        self.c,self.out,self.name=c,out,name
        self.start=1;self.best=-1.;self.rows=[];self.elapsed=0.
        if resume:
            state=torch.load(out/'last.pth',map_location='cpu',weights_only=True)
            from .resume_batch_policy import resume_config_matches
            if not resume_config_matches(state['config'], c, name) or state['model_name']!=name:
                raise ValueError('Checkpoint/config mismatch')
            model.load_state_dict(state['model_state']);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
            self.start=state['epoch']+1;self.best=state['best_metric'];self.rows=state['history'];self.elapsed=state['elapsed_seconds']
            restore_rng(state['rng']);write_history(out/'history.csv',self.rows)
            if not (out/'best.pth').is_file(): raise FileNotFoundError('best.pth missing')
            print(f'Resuming at epoch {self.start}',flush=True)
        self.device=device

    def finish(self,ep,row,metric,seconds):
        self.elapsed+=seconds
        row=dict(row,epoch_seconds=seconds,peak_cuda_allocated_mib=(torch.cuda.max_memory_allocated(self.device)/1048576 if self.device.type=='cuda' else None))
        self.rows.append(row)
        improved=metric>self.best
        if improved:self.best=metric
        state={'model_name':self.name,'model_state':self.model.state_dict(),'optimizer':self.opt.state_dict(),'scaler':self.scaler.state_dict(),'epoch':ep,'config':self.c,'best_metric':self.best,'history':self.rows,'elapsed_seconds':self.elapsed,'rng':rng_state()}
        if improved:save_checkpoint(self.out/'best.pth',state)
        save_checkpoint(self.out/'last.pth',state)
        write_history(self.out/'history.csv',self.rows)


def group_sizes(total,batch,accumulate):
    """Sample count per optimizer group, including the last short batch."""
    for start in range(0,total,batch*accumulate):
        yield min(batch*accumulate,total-start)


def train_epoch(model,loader,opt,scaler,device,amp,accumulate,loss_fn):
    model.train(); running=0.;seen=0; group_seen=0
    groups=iter(group_sizes(len(loader.dataset),loader.batch_size,accumulate))
    group_total=next(groups);opt.zero_grad(set_to_none=True)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    for batch in loader:
        with torch.amp.autocast('cuda',enabled=device.type=='cuda' and amp):
            loss,n=loss_fn(model,batch,device)
        if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
        scaler.scale(loss*n/group_total).backward()
        running+=loss.item()*n;seen+=n;group_seen+=n
        if group_seen==group_total:
            scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
            group_seen=0;group_total=next(groups,0)
    if group_seen or seen!=len(loader.dataset):raise RuntimeError('Unexpected batch/group size')
    return running/seen
