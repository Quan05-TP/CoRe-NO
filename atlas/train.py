"""Single-device training. The coordinator owns the test barrier and DAG."""
import json
import math
import random
import time
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from . import baselines
from .episodes import Stream, domains, pack, reveal, uniform, select_support, support, scales
from .qpe import QPE


def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def write(obj,path):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True),encoding='utf8')
    tmp.replace(path)


class Acquisition(nn.Module):
    """Fit actual improvement on random, nested masked measurements.
    Predict using only the current measurement set. No gradients into the predictor.
    """
    def __init__(self,model,learn):
        super().__init__()
        self.model=model
        self.head=nn.Sequential(nn.Linear(13,64),nn.SiLU(),nn.Linear(64,1)) if learn else None

    def forward(self,b):
        o=self.model(b)
        if self.head is None or not b['acquisition'] or not b['sx'].size(1):
            return o
        s=b['sx']
        with torch.no_grad():
            d=torch.cdist(s,s)
            m=b['mask'][:,None,:]
            near=d.masked_fill(~m,2.).amin(-1,keepdim=True)
            weight=torch.exp(-8*d)*m
            y=b['sy'].mean(-1,keepdim=True)
            local=weight@y/weight.sum(-1,keepdim=True).clamp_min(1.e-6)
            mu=o['mean'].detach()
            avg=(mu*b['w'][...,None]).sum(1)
            spread=((mu-avg[:,None]).square()*b['w'][...,None]).sum(1).sqrt()
            feat=torch.cat((s,near,local,weight.mean(-1,keepdim=True),
                            torch.cat((avg,spread),1)[:,None].expand(-1,s.size(1),-1)),-1)
        o['shared_gain']=self.head(feat).squeeze(-1)
        o.setdefault('gain',o['shared_gain'])
        return o


def build(row,config,data,device):
    name=row['model']
    if name=='QPE' or row['track']=='ablate':
        model=QPE(variant=name)
    else:
        model=baselines.build(name,row['task'],config,data)
    need=row['task'] in ('AR','CY','Darcy','Transport') and name!='NoGain'
    return Acquisition(model,need and any(p.requires_grad for p in model.parameters())).to(device)


def error(result,y,b):
    mse=((result['mean']-y).square()*b['w'][...,None]).sum(1)
    return (mse*b['cm']).sum(1)/b['cm'].sum(1)


def loss_on(model,sample):
    b,y,sy,mask,added=sample
    prior=None
    loss=0.
    for i in range(2 if sy.size(1) else 1):
        out=model(reveal(b,sy,mask if not i else mask|added,not i))
        per=error(out,y,b)
        value=per.mean()+out.get('aux',0.)
        if 'nll' in out:
            value=value+.1*out['nll'](y)
        if not i:
            prior=(out,per)
        else:
            before,pre=prior
            benefit=(pre-per).detach()
            for key in ('gain','shared_gain'):
                if key in before and before[key].requires_grad:
                    if key=='shared_gain' and before['gain'] is before[key]: continue
                    guess=(before[key]*added).sum(1)
                    value=value+.1*nn.functional.smooth_l1_loss(guess,benefit)
        loss=loss+value
    return loss/(i+1)


@torch.no_grad()
def validate(model,streams,heldout=False,mini=False):
    model.eval()
    scores=[]
    for task in streams.tasks:
        data=streams.val[task]
        n=min(8 if mini else 128,len(data))
        idx=np.linspace(0,len(data)-1,n,dtype=int)
        support_set=select_support(streams.train[task],16) if heldout else []
        norm=scales(support_set) if heldout else streams.norm[task]
        ctx=support(support_set)
        losses=[]
        for start in range(0,n,8):
            b,y,sy=pack([data[int(j)] for j in idx[start:start+8]],norm,ctx,streams.device)
            o=model(reveal(b,sy,uniform(sy)))
            losses.append(error(o,y,b).sqrt())
        scores.append(torch.cat(losses).mean().item())
    model.train()
    value=float(np.mean(scores))
    if not math.isfinite(value): raise ArithmeticError('nonfinite validation')
    return value


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configuration(row,root):
    choices=[]
    for key in filter(None,row['depends_on'].split('|')):
        d=json.loads((root/'done'/(key+'.json')).read_text())
        choices.append((d['val'],d['config']))
    return min(choices)[1] if choices else row['config']


@lru_cache(maxsize=2)
def cached(root,tasks,device):
    return Stream(root,tasks,device)


def fit(row,root,out,device,smoke=0):
    seed=int(row['seed'])
    seed_all(seed)
    config=configuration(row,out)
    tasks=domains(row)
    streams=cached(root,tasks,device)
    key=row['id']
    last=out/'state'/(key+'.pt')
    best=out/'weights'/(key+'.pt')
    start=time.monotonic()
    model=build(row,config,streams.train.get(row['task']),device)
    params=[p for p in model.parameters() if p.requires_grad]
    rate={'A':1e-4,'B':3e-4,'C':1e-3}[config]
    opt=torch.optim.AdamW(params,lr=rate,weight_decay=.01) if params else None
    cap=60*int(row['cap_A800_min'])
    exposure=row['track']=='exposure'
    heldout=row['track']=='heldout'
    limit=smoke or (5000 if exposure else 10**9)
    j=step=best_step=0
    best_val=float('inf')
    invalid=[]
    used=0.
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        if state['key']!=key or state['config']!=config: raise ValueError(key)
        model.load_state_dict(state['model'])
        if opt: opt.load_state_dict(state['opt'])
        step,j,best_val,best_step,used=state['counters']
        invalid=state.get('invalid',[])
        torch.set_rng_state(state['cpu_rng'])
        if device.type=='cuda': torch.cuda.set_rng_state(state['gpu_rng'],device)
        random.setstate(state['random'])
        np.random.set_state(state['numpy'])
        if hasattr(model.model,'_counter'): model.model._counter=state['phase']
        del state
    start_used=used
    checkpoint=time.monotonic()
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    checks=1 if smoke or not opt else 10
    while True:
        elapsed=start_used+time.monotonic()-start
        frac=step/limit if exposure or smoke else elapsed/cap
        finish=step>=limit or (not smoke and elapsed>=cap) or not opt
        if (step or not opt) and (finish or (j<checks-1 and frac*checks>=j+1)):
            val=validate(model,streams,heldout,smoke)
            j+=1
            if val<best_val:
                best_val,best_step=val,step
                save(model.state_dict(),best)
            if exposure and step%500==0 and step:
                save(model.state_dict(),out/'state'/f'{key}.{step}.pt')
            if finish: break
        if time.monotonic()-checkpoint>90:
            save(dict(key=key,config=config,model=model.state_dict(),opt=opt.state_dict() if opt else None,
                      cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                      random=random.getstate(),numpy=np.random.get_state(),phase=getattr(model.model,'_counter',0),
                      invalid=invalid,counters=(step,j,best_val,best_step,start_used+time.monotonic()-start)),last)
            checkpoint=time.monotonic()
            print('progress',key,step,round(elapsed),flush=True)
        lr=rate*min(1.,max(.01,frac/.05))*(.5+.5*math.cos(math.pi*max(0.,min(1.,(frac-.05)/.95))))
        for group in opt.param_groups: group['lr']=lr
        opt.zero_grad(set_to_none=True)
        sample=streams.sample(seed,step,heldout)
        loss=loss_on(model,sample)
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        except RuntimeError as exc:
            if 'non-finite' not in str(exc) or exposure or smoke:
                raise
            # Never step Adam on invalid gradients. Retain the time charge
            # and log each missed minibatch. Repeated divergence fails closed.
            if len(invalid)>=3 or (invalid and step-invalid[-1]<100):
                raise
            invalid.append(step)
            print('SKIP_INVALID',key,step,flush=True)
            opt.zero_grad(set_to_none=True)
            step+=1
            continue
        opt.step()
        step+=1
    from .run import digest
    result=dict(key=key,config=config,steps=step,best_step=best_step,val=best_val,checks=j,
                seconds=start_used+time.monotonic()-start,params=sum(p.numel() for p in params),
                peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                smoke=bool(smoke),sha256=digest(best),skipped_batches=invalid,updates=step-len(invalid))
    write(result,out/'done'/(key+'.json'))
    if last.exists(): last.unlink()
    return result

