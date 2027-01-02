"""Can the coordinate system for a timing field be inferred from a waveform?

Use *only* the last 1024 training records for this diagnostic. Omit them
from covariance fitting. No ground-truth image, injection type or shift
enters candidate selection. Parameters and interventions are synthetic.
"""
from pathlib import Path
import math,json,sys,time
import torch
import numpy as np
from closure import frame,solve,Precision
from geometry536 import geometry,nuisance
from probe520 import data
from profile_calibration import precision_models,infer_score
from reliability import transform
from profiles512 import disparity
from stage import sha,put
from effects import publish

def menu(theta):
    index=torch.arange(32,device=theta.device)*(-2*math.pi/32)
    q=frame(32,theta.device)
    return {'cosine':(q[:11],q[1:11]),'cycle':geometry(index),'fitted':geometry(theta)}

def train_graph(x):
    # Reserve 1024 records for intervention pairs and 3976 for scoring covariance.
    mods=precision_models(x[:9000],strength=.0000002)
    evidence=Precision(x[9000:-1024],64,.00001)
    return mods,evidence

def choose(mods,evidence,z,bases):
    modes=[]
    for basis in bases.values():
        _,tt,gg=solve(mods,z,basis,(1.,1.),'gn',4)
        modes.append(torch.stack((tt,gg),2))
    allfields=torch.stack(modes,1)
    val=infer_score(evidence,z,allfields)
    assert torch.isfinite(val).all()
    choice=val.argmin(1)
    q=allfields[torch.arange(len(z),device=z.device),choice]
    w=(val.amin(1,keepdim=True).clamp_min(1.)/val.clamp_min(1.)).pow(10.)
    avg=(allfields*w[:,:,None,None]).sum(1)/w.sum(1)[:,None,None]
    return torch.cat((allfields,q[:,None],avg[:,None]),1),choice

@torch.no_grad()
def run(root,task):
    torch.set_num_threads(4)
    home=root.parent
    t0=time.monotonic()
    x=data(home,task,'train')
    assert len(x)==14000 and x.shape[2]==320
    ids=range(0,4)if task=='sv'else range(4,8)
    directions=torch.from_numpy(np.concatenate([np.load(home/'phase'/f'phase{i}.npz')['theta']for i in ids]))
    assert directions.shape==(32,3)
    theta=directions[:,0].float()
    theta=theta-theta[0]
    order=torch.arange(32)*(-2*math.pi/32)
    bases=menu(theta)
    mods,evidence=train_graph(x)
    y=x[-1024:]
    a,b=nuisance(order,532481,len(y))
    c,d=nuisance(theta,532481,len(y))
    u,v=nuisance(theta,275751,len(y))
    rows=[]
    for name,t,g in [('order',a,b),('fitted',c,d),('both',.707*(a+u),.707*(b+v)),
                     ('untouched',a*0.,b*0.)]:
        z=transform(y,t,g)
        pieces=[choose(mods,evidence,V,bases)for V in z.split(32)]
        est,decision=[torch.cat(a)for a in zip(*pieces)]
        cnt=torch.bincount(decision,minlength=3).tolist()
        assert sum(cnt)==len(y)
        errors=[]
        for k,basis in enumerate(list(bases)+['selected','combined']):
            tt,gg=est[:,k].unbind(2)
            im=transform(z,-tt,-gg)
            e=disparity(im,y)
            errors.append(e)
            assert torch.isfinite(e).all()
            row=dict(task=task,family=name,basis=basis,n=len(t),raw=float(disparity(z,y).mean()),
                    wave=float(e.mean()),delay=float((tt-t).square().mean().sqrt()),
                    gain=float((gg-g).square().mean().sqrt()),cosine=cnt[0],cycle=cnt[1],fitted=cnt[2])
            rows.append(row)
        oracle=float(torch.stack(errors[:3],1).amin(1).mean())
        for r in rows[-5:]:r['oracle']=oracle
        print('comparison',task,name,[round(float(v.mean()),6)for v in errors],round(oracle,6),cnt,
              round(time.monotonic()-t0,1),flush=True)
    dest=root/(task+'.csv')
    publish(dest,rows)
    put(root/(task+'.json'),dict(task=task,digest=sha(dest),time=time.monotonic()-t0))
    print('complete',task,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
