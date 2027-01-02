"""Training-only diagnostic for the unrestricted calibration path.

Independent CPU draws, without the neural impulse correction. An oracle
interpolation is a diagnostic bound and never a selection rule. This
experiment has no effect on the confirmatory queues.
"""
from pathlib import Path
import sys,time,math
import numpy as np
import torch
from evidence551 import select_model,refine_decision
from orbit550 import Orbit,observed_pair
from parallax561 import geometry,derivative
from project521 import expand
from probe520 import data
from profile546 import refine
from profiles512 import sample,disparity
from reliability import transform
from effects import publish

def basis(x):
    return torch.linalg.qr(x.double(),mode='reduced').Q.float()

def project(x,q):
    return (x@q)@q.T

def profile(v,p):
    return transform(v,-p[:,:,0],-p[:,:,1])

def interpolation(z,a,b):
    d=(b-a).flatten(1)
    s=((z-a).flatten(1)*d.conj()).real.sum(1)
    return (s/d.abs().square().sum(1).clamp_min(1.e-18)).clamp(0.,1.)

def features(low,hi,geom):
    dt,dg=(hi-low).unbind(-1)
    shift=project(dt,geom)
    return torch.stack([shift.square().mean(1).sqrt(),(dt-shift).square().mean(1).sqrt(),
                         dg.square().mean(1).sqrt()],1)

def candidates(model,y,geom,control):
    # Routing cannot see the actual effect type or original waveform.
    est,cost=model.rank(y)
    winner=select_model(est,cost,model.df)
    default=refine_decision(model,y,est,winner,model.groups)
    u=model.groups[-1]
    low=est[:,-1]
    tx,gx=low.unbind(2)
    # Same uncontrolled free transition except for its initialization.
    def solve(t,g):
        return torch.stack(refine(model.high,y,u,t,g,5,1.e-5,(1.,1.)),2)
    high=solve(tx,gx)
    cold=solve(torch.zeros_like(tx),torch.zeros_like(gx))
    change=high-low
    def suppress(q):
        h=change.clone()
        h[:,:,0]-=project(change[:,:,0],q)
        return low+h
    joint=basis(torch.cat([v[0].T for v in model.groups[:-1]],1))
    no_move=suppress(geom)
    views={'original':default,'low_free':low,'high_free':high,'cold_free':cold,
           'preserve_motion':no_move,'preserve_random':suppress(control),
           'preserve_structured':suppress(joint),'shrink':low+.35*(no_move-low)}
    assert all(torch.isfinite(v).all()for v in views.values())
    return winner,views,features(low,high,geom)

def run(home,task):
    assert task in ('sv','sm')
    torch.set_num_threads(4)
    start=time.monotonic()
    out=home/'mixture563'
    out.mkdir(exist_ok=True)
    a=data(home,task,'train')
    train=a[:10500]
    ids=torch.arange(13856,14000)
    truth=a[ids]
    geom=basis(torch.tensor(derivative(geometry(home,task),np.zeros(2))))
    draw=torch.randn(32,2,generator=torch.Generator().manual_seed(4591))
    control=basis(draw-project(draw.T,geom).T)
    assert (geom.T@control).abs().max()<1.e-6
    model=Orbit(train,expand(train),160)
    print('fit',task,round(time.monotonic()-start,3),flush=True)
    rows=[]
    for kind in ('mix','independent2','smooth5','sector2','smooth2','clean','echo'):
        y=sample(truth,ids,kind,85233)
        w,views,stats=candidates(model,y,geom,control)
        orig=profile(y,views['original'])
        free=(w==len(model.groups))
        dt,dg,res=observed_pair(y,truth)
        if kind!='echo':assert res.max()<.002
        seq={k:profile(y,v)for k,v in views.items()}
        seq['input']=y
        for key in ('high_free','preserve_motion','preserve_random','preserve_structured'):
            alt=seq[key]
            # Score the feasibility of a record-adaptive wave blend.
            alpha=interpolation(truth,orig,alt)
            seq['oracle_'+key]=orig+(alt-orig)*alpha[:,None,None]
            seq['routed_'+key]=torch.where(free[:,None,None],alt,orig)
        base=disparity(orig,truth)
        for name,x in seq.items():
            e=disparity(x,truth)
            assert torch.isfinite(e).all()
            if name.startswith('oracle_'):assert (e<=base+3.e-6).all()
            row=dict(task=task,kind=kind,variant=name,records=len(truth),free_count=int(free.sum()),
                     mean=float(e.mean()),median=float(e.median()),p90=float(e.quantile(.9)),
                     improved=int((e+1.e-6<base).sum()),worse=int((e>base+1.e-6).sum()),
                     mean_motion_update=float(stats[:,0].mean()),
                     mean_other_update=float(stats[:,1].mean()),mean_gain_update=float(stats[:,2].mean()),
                     delay_motion='',delay_other='',gain='')
            if name in views and kind!='echo':
                t,g=views[name].unbind(-1)
                d=t-dt
                shift=project(d,geom)
                rms=lambda v:float(v.square().mean().sqrt())
                row.update(delay_motion=rms(shift),delay_other=rms(d-shift),gain=rms(g-dg))
            rows.append(row)
        print(task,kind,int(free.sum()),*[round(float(disparity(seq[k],truth).mean()),6)
              for k in ('original','high_free','preserve_motion','preserve_random','shrink','oracle_preserve_motion')],
              round(time.monotonic()-start,2),flush=True)
    assert len(rows)==119
    publish(out/(task+'.csv'),rows)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
