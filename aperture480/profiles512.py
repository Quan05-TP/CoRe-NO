"""Paired calibration experiment without a reconstruction network.

The controller gets complex spectra from a single record. Neither true offsets,
corruption family, record index nor pressure map are inputs to the controller.
"""
import math,json,time,sys
from pathlib import Path
import numpy as np
import torch
from calcheck import fit
from stage import sha,put
from spectral import tick,real,spec
from profile_calibration import spectra,candidates,infer_score,decision,apply,precision_models
from reliability import transform,drift
from closure import Precision

REGIMES=('clean','sector2','smooth2','independent2','smooth5','mix','echo')
SALT={'train':172319,'val':106581,'test':651201}

def sample(y,idx,kind,salt):
    if kind=='mix':
        # Correlated timing and gain, with an unaligned receiver discontinuity.
        _,a,b=drift(y,idx,'smooth2',salt+2791)
        _,c,d=drift(y,idx,'sector2',salt+721)
        _,e,f=drift(y,idx,'independent1',salt+1747)
        c,d=c.roll(3,1),d.roll(3,1)
        return transform(y,.8*a+.6*c+.35*e,.8*d+.45*b+.3*f)
    if kind=='echo':
        # Weak delayed replica. Deliberately outside the phase-only forward family.
        _,t,g=drift(y,idx,'smooth2',salt+1081)
        return .81*y+.19*transform(y,9.+t,g)
    if kind=='training':
        # Identical distribution for every competing algorithm.
        gen=torch.Generator(device=y.device).manual_seed(salt+217)
        draw=torch.rand(40000,3,device=y.device,generator=gen)[idx]
        a=b=0.
        for j,key in enumerate(('sector2','smooth2','independent2')):
            w=((4*draw[:,:1]).long()==j).float()
            _,dt,dg=drift(y,idx,key,salt+177*j)
            a=a+w*dt
            b=b+w*dg
        return transform(y,a*(.22+draw[:,1:2]*1.53),b*(.45+draw[:,2:3]))
    return drift(y,idx,kind,salt)[0]

class Profile:
    def __init__(self,source,strength=.0000002,n=9500,penalty=50.):
        assert source.ndim==3 and source.shape[1]==32 and source.shape[2]>=64
        self.mods=precision_models(source[:n],strength=strength)
        self.test=Precision(source[n:],64,.00001)
        self.scale=self.test.energy(source[:1500]).mean()/(64*32*2)
        self.penalty=penalty

    def evidence(self,y):
        low=y[:,:,:64]
        est=candidates(self.mods,low,(1.,1.),'gn')
        cost=infer_score(self.test,low,est)/self.scale
        return est,cost

    def infer(self,y):
        est,cost=self.evidence(y)
        score=decision(cost,est,self.penalty)
        corr,dt,dg,wt=apply(y,est,score,.2)
        return corr,est,cost,wt

def image(op,v):
    return next(op.iteration(op.data(v),(12,),.015))[1]

def disparity(x,q):
    return ((x-q).flatten(1).norm(dim=1)/q.flatten(1).norm(dim=1))

def gradients(x):
    z=x.reshape(-1,256,256)
    return torch.cat([z.diff(dim=1).flatten(1),z.diff(dim=2).flatten(1)],dim=1)

def estimate(profile,y):
    est,cost=profile.evidence(y)
    base=decision(cost,est,profile.penalty)
    pred,dt,dg,wt=apply(y,est,base,.2)
    yield 'untouched',y
    yield 'sector',transform(y,*(-est[:,1]).unbind(-1))
    yield 'smooth',transform(y,*(-est[:,2]).unbind(-1))
    yield 'free',transform(y,*(-est[:,3]).unbind(-1))
    yield 'profile',pred
    # Adaptive dimension penalty with stronger protection of the identity
    # hypothesis. Test each choice even when the data favour free correction.
    for penalty in (10.,200.):
        yield 'complex%d'%penalty,apply(y,est,decision(cost,est,penalty),.2)[0]
    # Select a local neighbourhood to refine using full-field correlations.
    free=profile.mods[-1]
    a,b=dt,dg
    for _ in range(4):
        a,b=free.one(y,a,b,'free',(.25,.25),'gn')
    t=transform(y,-a,-b)
    yield 'refine',(1.-wt[:,:1,None])*t+wt[:,:1,None]*y

@torch.no_grad()
def run(root,slot):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    task='sv' if slot<4 else 'sm'
    split=slot%4
    st=tick()
    home=root.parent
    op,_,_=fit(home,task,320,.04,0)
    print('solver',task,slot,round(tick()-st,3),flush=True)
    src=spectra(home,96,task,'train')
    profile=Profile(src)
    z=spectra(home,320,task,'val')
    dr=home/'cache'/task/'val'
    assert sha(dr/'pressure.npy')==json.loads((dr/'pressure.json').read_bytes())['sha256']
    x=torch.from_numpy(np.load(dr/'pressure.npy',mmap_mode='c')).cuda().flatten(1)
    assert len(src)==14000 and len(z)==len(x)==1000
    ids=torch.arange(split,len(x),4,device=z.device)
    print('input',task,slot,len(ids),round(tick()-st,3),flush=True)
    out={}
    for condition in REGIMES:
        pieces={}
        for idx in ids.split(128):
            y0=z[idx]
            target=x[idx]
            observed=sample(y0,idx,condition,SALT['val'])
            for tag,y in estimate(profile,observed):
                u=image(op,y)
                v=torch.stack([disparity(y,y0),disparity(u,target),disparity(gradients(u),gradients(target))],1)
                pieces.setdefault(tag,[]).append(v)
        scores={k:torch.cat(v).cpu().numpy() for k,v in pieces.items()}
        assert all(np.isfinite(q).all() for q in scores.values())
        print('error',task,slot,condition,[(k,round(float(v[:,1].mean()),5)) for k,v in scores.items()],
              round(tick()-st,2),flush=True)
        out.update({condition+'_'+k:v for k,v in scores.items()})
    dst=root/f'paired{slot}.npz'
    with dst.open('xb') as f:np.savez(f,ids=ids.cpu().numpy(),**out)
    put(dst.with_suffix('.json'),dict(task=task,slot=slot,wall=tick()-st,sha256=sha(dst)))
    print('done',slot,round(tick()-st,2),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
