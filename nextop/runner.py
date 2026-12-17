"""Single-GPU runner for disjoint, external-only reconstruction experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from atlas import baselines
from atlas.train import error, seed_all
from . import data, response

MODELS=('Response','Free','Direct','InSample')
CONTROLS=('DeepONet','FNO','CNO','GINO','Transolver','GlobalGaussian','TNP',
          'MIMONet','LearnedCondensation')
LIFTS=('Lift','JointLift','RawLift','Conditional','DualConditional','LinearConditional',
       'SharedJoint','SignLift')
PROPAGATORS=('Propagate','JointModes','NoTrend','ModeOnly','MeshDual','MeshLinear','NoMesh')
SPECIAL=('ReflectionDirect','IDWRidge','RotationDirect','PanelDirect','PressureGF',
         'MGN_history','XRIGNO','XGAOT')
TRACES=('Continuity','ContinuityPRESS','NoFlux')
FLOWS=('Flow','FlowRidge','FlowStraight','FlowPotential')
WEAK=('Variational','WeakModes')
PREVIOUS=('QPE','NoCompression')
ARMS=(*MODELS,'Base','Kernel',*CONTROLS,*LIFTS,*PROPAGATORS,*SPECIAL,*TRACES,*FLOWS,*WEAK,*PREVIOUS)
DEFAULT=('Response','Free','Direct','InSample','Base','Kernel','DeepONet','FNO',
         'GINO','GlobalGaussian','Transolver')
clock=time.perf_counter


def visible(batch):
    z={k:v for k,v in batch.items() if k!='y'}
    response.valid_inputs(z)
    return z


def take(b,j):
    return {k:v[j] for k,v in b.items()}


def sync(x):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)


def packet(ref,b):
    pieces=[ref.prepare(take(b,slice(i,i+16))) for i in range(0,len(b['x']),16)]
    return {k:torch.cat([p[k] for p in pieces]) for k in pieces[0]}


class Fit(nn.Module):
    """Every model sees the same external readings, coordinates and training labels."""
    def __init__(self,train,arm):
        super().__init__()
        self.arm=arm
        self.mesh=False
        if arm in (*MODELS,'Base'):
            self.ref=response.Reference(train)
            if arm in MODELS:
                self.model=response.Response(variant=arm)
        elif arm=='Kernel':
            from .kernel import Kernel
            self.model=Kernel(train)
        elif arm in SPECIAL:
            from . import experts
            self.expert=experts.build(train,arm)
        elif arm in PREVIOUS:
            from atlas.qpe import QPE
            self.model=QPE(variant=arm)
        elif arm in TRACES:
            from .continuity import Continuity
            self.mesh=True
            self.model=Continuity(train,arm)
        elif arm in FLOWS:
            from .flow import Flow
            self.model=Flow(train,arm)
        elif arm in WEAK:
            from .variational import Variational
            self.model=Variational(train,order=12 if arm=='WeakModes' else 0)
        elif arm in PROPAGATORS:
            from .propagate import WavePacket,Propagator
            from .mesh import Mesh,applicable
            self.mesh=(arm!='NoMesh' and applicable(train))
            if self.mesh:
                mode={'MeshDual':'dual','MeshLinear':'linear'}.get(arm,'geometry')
                self.model=Mesh(train,mode)
            else:
                self.coordinates=WavePacket(train)
                self.model=Propagator(arm,enabled=self.coordinates.enabled)
        elif arm in LIFTS:
            from .lift import Coordinates, Lift
            if arm.endswith('Conditional') or arm=='SharedJoint':
                from .mesh import applicable, Mesh
                self.mesh=applicable(train)
            if self.mesh:
                self.model=Mesh(train,{'Conditional':'geometry','SharedJoint':'geometry','DualConditional':'dual',
                                       'LinearConditional':'linear'}[arm])
            else:
                self.coordinates=Coordinates(train,force_all=arm=='RawLift',signed_only=arm=='SignLift')
                self.model=Lift(arm)
        elif arm in CONTROLS:
            self.model=baselines.build(arm,None)
            mu,sd=response.scale_fit(train['x'][...,2:],train['xm'],(0,1))
            self.register_buffer('mu',mu)
            self.register_buffer('sd',sd)
        else:
            raise ValueError(arm)

    def encode(self,d):
        response.valid_inputs(d)
        if self.arm in (*MODELS,'Base'):
            return packet(self.ref,d)
        if self.arm in LIFTS or self.arm in PROPAGATORS:
            return d if self.mesh else self.coordinates(d)
        if self.arm in ('Kernel',*WEAK,*TRACES,*PREVIOUS):
            return d
        if self.arm in FLOWS:
            return self.model.encode(d)
        if self.arm in SPECIAL:
            return self.expert.encode(d)
        x=d['x']
        v=((x[...,2:]-self.mu)/self.sd).clamp(-8,8)
        return dict(d,x=torch.cat((x[...,:2],v),-1).masked_fill(~d['xm'][...,None],0.))

    def cache(self,train):
        features=self.encode(visible(train))
        if self.arm in MODELS and self.arm!='InSample':
            return self.ref.blocked(train,features)
        return features

    def forward(self,d):
        if 'y' in d:
            raise ValueError('labels passed to model')
        if self.arm=='Base':
            return {'mean':d['base']}
        if self.arm in (*CONTROLS,*PREVIOUS):
            return self.model(dict(d,acquisition=False))
        if self.arm in SPECIAL:
            return self.expert(d)
        return {'mean':self.model(d)}


@torch.no_grad()
def predict(model,public,batch=8):
    """Complete all predictions before passing them to the scorer."""
    model.eval()
    response.valid_inputs(public)
    pieces=[]
    for i in range(0,len(public['x']),batch):
        d=take(public,slice(i,i+batch))
        pieces.append(model(model.encode(d))['mean'].clone())
    y=torch.cat(pieces)
    if not torch.isfinite(y).all():
        raise ValueError('nonfinite predictions')
    return y


def score(pred,d):
    if pred.shape!=d['y'].shape:
        raise ValueError('wrong prediction dimensions')
    v=error({'mean':pred.double()},d['y'].double(),d).sqrt()
    if not torch.isfinite(v).all():
        raise ValueError('nonfinite score')
    return v.tolist()


def run(train,val,task,arm,seed,seconds,batch=16,matched=200,max_steps=None):
    if arm in SPECIAL:
        from .experts import EXPERTS
        if arm not in EXPERTS[task]:
            raise ValueError('wrong system for expert')
    device=train['x'].device
    if device.type=='cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    seed_all(seed)
    sync(train['x'])
    start=clock()
    model=Fit(train,arm).to(device)
    params=[p for p in model.parameters() if p.requires_grad]
    snapshot=None
    step=0
    prefix_time=0.
    if params:
        cache=model.cache(train)
        opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.01)
        rng=torch.Generator(device=device).manual_seed(seed+391)
    sync(train['x'])
    setup=clock()-start
    elapsed=setup
    while params and (step==0 or (elapsed<seconds and (not max_steps or step<max_steps))):
        # An identical learning rate and object stream for the matched prefix.
        phase=max(0.,min(1.,(elapsed-prefix_time)/max(seconds-prefix_time,.001))) if step>matched else 0.
        lr=.0003*min(1.,(step+1)/25)*(.55+.45*math.cos(math.pi*phase))
        opt.param_groups[0]['lr']=lr
        ix=torch.randint(len(train['x']),(batch,),device=device,generator=rng)
        b=take(cache,ix)
        y=train['y'][ix]
        mass=dict(cm=train['cm'][ix],w=train['w'][ix])
        opt.zero_grad(set_to_none=True)
        result=model(b)
        loss=error(result,y,mass).mean()+result.get('aux',0.)
        if 'nll' in result:
            loss=loss+.1*result['nll'](y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        step+=1
        if step==matched:
            snapshot={k:p.detach().clone() for k,p in model.named_parameters()}
            sync(train['x'])
            prefix_time=clock()-start
        if step%4==0 or step==max_steps or step==matched:
            sync(train['x'])
            elapsed=clock()-start
    sync(train['x'])
    elapsed=clock()-start
    t=clock()
    pred=predict(model,visible(val))
    sync(train['x'])
    cost=clock()-t
    matched_pred=None
    if snapshot is not None:
        with torch.no_grad():
            for k,p in model.named_parameters():
                p.data,snapshot[k]=snapshot[k],p.data
        matched_pred=predict(model,visible(val))
        with torch.no_grad():
            for k,p in model.named_parameters():
                p.data=snapshot[k]
    result=dict(task=task,arm=arm,seed=seed,steps=step,seconds=elapsed,setup=setup,
                mesh=model.mesh,signed=(model.coordinates.signed.tolist()
                                        if hasattr(model,'coordinates') else None),
                cap=seconds,batch=batch,matched_steps=matched,
                matched_seconds=prefix_time if snapshot is not None else None,
                params=sum(p.numel() for p in params),inference=cost,
                state_elements=sum(v.numel() for v in model.state_dict().values()),
                peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                errors=score(pred,val),matched_errors=score(matched_pred,val) if snapshot is not None else None)
    return result,model


def save(out,result,model=None):
    key='{task}.{arm}.{seed}'.format(**result)
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    p=out/(key+'.json')
    if p.exists():
        raise FileExistsError(p)
    if model is not None:
        state=out/'weights'/(key+'.pt')
        state.parent.mkdir(exist_ok=True)
        tmp=state.with_suffix('.part')
        torch.save(model.state_dict(),tmp)
        result['sha256']=hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(state)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,allow_nan=False,sort_keys=True)+'\n',encoding='utf8')
    tmp.replace(p)
    print('done',key,result['steps'],round(result['seconds'],3),
          round(sum(result['errors'])/len(result['errors']),6),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--tasks',nargs='+',choices=data.TASKS,default=data.TASKS)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=DEFAULT)
    p.add_argument('--seeds',nargs='+',type=int,default=[13,29,47])
    p.add_argument('--seconds',type=float,default=30)
    p.add_argument('--train-count',type=int,default=512)
    p.add_argument('--val-count',type=int,default=96)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--max-steps',type=int)
    p.add_argument('--save-weights',action='store_true')
    a=p.parse_args()
    for task in a.tasks:
        train,val,meta=data.get_data(a.root,task,a.device,train_count=a.train_count,
                                     val_count=a.val_count,
                                     validation='center' if task in data.CENTERS else 'auto')
        for seed in a.seeds:
            for arm in a.arms:
                result,model=run(train,val,task,arm,seed,a.seconds,a.batch,max_steps=a.max_steps)
                save(a.out,dict(result,meta=meta),model if a.save_weights else None)
                del model


if __name__=='__main__':
    main()
