"""Union of propagation coordinate systems. Training signals only.

Compare fixed and adaptive families at the same frequency cutoff.
The dimension surcharge is a diagnostic hyperparameter, not a Bayes factor.
"""
import math,sys,time
from pathlib import Path
import numpy as np
import torch
from closure import solve
from geometry536 import nuisance
from selection537 import menu,train_graph
from probe520 import data
from reliability import transform
from profile_calibration import infer_score
from profiles512 import disparity
from effects import publish
from stage import put,sha

def extend(theta):
    bases=menu(theta)
    z=torch.cat([bases[k][1] for k in ('cycle','fitted')]).double()
    z=z-z.mean(1,keepdim=True)
    eig,U=torch.linalg.eigh(z.T@z)
    G=U[:,eig>.01].T.float()
    T=torch.cat([torch.ones_like(G[:1])/math.sqrt(32),G])
    assert 10<=len(G)<=20 and (T@T.T-torch.eye(len(T))).abs().max()<1.e-5
    bases['joint']=(T,G)
    return bases

def preselect(mods,evidence,z,bases,scale):
    raw=[torch.stack(solve(mods,z,basis,(1.,1.),'gn',4)[1:],2) for basis in bases.values()]
    fields=torch.stack([*raw,torch.zeros_like(raw[0])],1)
    score=infer_score(evidence,z,fields)/scale
    dim=z.real.new_tensor([len(t)+len(g) for t,g in bases.values()]+[0])
    decision=(score+50.*dim[None]).argmin(1)
    assert torch.isfinite(score).all()
    F=fields[torch.arange(len(z)),decision]
    return torch.cat((fields,F[:,None]),1),decision

@torch.no_grad()
def run(root,task):
    torch.set_num_threads(4)
    home=root.parent
    start=time.monotonic()
    x=data(home,task,'train')
    assert len(x)==14000 and x.shape[2]==320 and task in ('sv','sm')
    ids=range(4) if task=='sv' else range(4,8)
    th=torch.from_numpy(np.concatenate([np.load(home/'phase'/f'phase{i}.npz')['theta'] for i in ids]))[:,0].float()
    th=th-th[0]
    order=torch.arange(32)*(-2*math.pi/32)
    bases=extend(th)
    mods,evidence=train_graph(x)
    scale=float(evidence.energy(x[:1500]).mean()/(64*32*2))
    assert 0.<scale<1.e9
    y=x[-1024:]
    a,b=nuisance(order,532481,len(y))
    c,d=nuisance(th,532481,len(y))
    u,v=nuisance(th,275751,len(y))
    E=torch.randn((2,len(y),32),generator=torch.Generator().manual_seed(593215))
    E=E-E.mean(-1,keepdim=True)
    rows=[]
    for name,t,g in [('order',a,b),('fitted',c,d),('both',.707*(a+u),.707*(b+v)),
                      ('independent',3*E[0],.07*E[1]),('untouched',0.*a,0.*b)]:
        z=transform(y,t,g)
        pieces=[preselect(mods,evidence,V,bases,scale) for V in z.split(32)]
        estimates,chosen=[torch.cat(q) for q in zip(*pieces)]
        cnt=torch.bincount(chosen,minlength=5).tolist()
        names=[*bases,'unchanged']
        errors=[]
        for j,k in enumerate([*names,'decision']):
            tt,gg=estimates[:,j].unbind(2)
            err=disparity(transform(z,-tt,-gg),y)
            assert torch.isfinite(err).all()
            errors.append(err)
            rows.append(dict(task=task,family=name,basis=k,n=len(t),joint_df=sum(map(len,bases['joint'])),
                             scale=scale,wave=float(err.mean()),delay=float((tt-t).square().mean().sqrt()),
                             gain=float((gg-g).square().mean().sqrt()),**dict(zip(names,cnt))))
        oracle=float(torch.stack(errors[:-1],1).amin(1).mean())
        for r in rows[-6:]:r['oracle']=oracle
        print('metrics',name,[round(float(e.mean()),5)for e in errors],cnt,round(time.monotonic()-start,1))
    dest=root/(task+'.csv')
    publish(dest,rows)
    put(root/(task+'.json'),dict(task=task,digest=sha(dest),time=time.monotonic()-start))
    print('complete',task)

if __name__=='__main__': run(Path(sys.argv[1]),sys.argv[2])
