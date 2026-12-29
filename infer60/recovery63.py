"""Stratified common-clock experiments, isolated from all transfer files."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure
from reach53.aperture import NAMES,make_packet,design,CORE
from .forecast62 import reader
from .ledger63 import previous,BASE_LOCK,GAP,table,ar
from .subspace63 import READERS,EXTRAS,Continue,norm,center,lift

METHODS=("Gradient","WaveSet","Continuation","NoCarrier","SparseOnly","NoHeldFace",
         "NoPhase","Bare","OnlyShell","OnlySmooth","HalfStep")
# One physically meaningful common wavenumber magnitude in every realization.
COUNTS=(1,2,4,8,16,32)
SIGMA=(0.,.001,.02)
FREQ=(.125,1.)
N=640


def worlds(n,m,seed):
    rng=np.random.default_rng(seed)
    k=np.exp(rng.uniform(np.log(.025),np.log(1.6),(n,1)))
    ang=rng.uniform(-np.pi,np.pi,(n,m))
    phase=rng.uniform(-np.pi,np.pi,(n,m))
    amp=rng.normal(size=(n,m))/np.sqrt(m)
    kx=k*np.cos(ang)
    ky=k*np.sin(ang)
    def f(x,t,w):
        arg=(x[:,0]+.5)*kx[:,:,None]+(x[:,1]+.5)*ky[:,:,None]
        return (amp[:,:,None]*np.cos(arg+phase[:,:,None]-w*t)).sum(1)
    layouts=design(GAP)
    address,index=np.unique(layouts.reshape(-1,3),axis=0,return_inverse=True)
    noise=rng.normal(size=(n,len(address)))
    for w in FREQ:
        target=f(np.asarray(CORE),0,w)-f(np.asarray(CORE),-1,w)
        z=f(address,address[:,2],w)
        for s in SIGMA:
            values=(z+s*noise)[:,index].reshape(n,6,75).astype("f")
            assert (values[:,:,:27]==values[:,:1,:27]).all()
            yield w,s,values,target,k[:,0]


@torch.no_grad()
def run(home,dest,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    locked=previous(home,BASE_LOCK)
    net,rec=reader(home,slot,"time","Gradient")
    assert rec["file"]==locked["trained"][str(slot)]["Gradient"]
    law=Continue(GAP,"cuda")
    out=[]
    def tt(q):return torch.as_tensor(q,device="cuda")
    ix=[READERS.index(m)for m in METHODS[1:]]
    for m in COUNTS:
        for w,s,values,label,k in worlds(N,m,63400240+slot*101+m):
            y=center(tt(label))
            den=norm(y)
            pilot=tt(values[:,0,:27])
            a=torch.cat([law.decide(b)[0]for b in pilot.split(128)])[:,0]
            phi,coherence,_=lift(pilot)
            batches=[]
            notes=[]
            for j in range(6):
                x=tt(make_packet(values[:,j],j,GAP,np.ones(N)))
                pred=[]
                support=[]
                for b in x.split(128):
                    base=net(b)
                    allv,z=law.adjust(b[:,:75],base,j)
                    f=torch.cat([base[:,None],allv[:,ix]],1)
                    pred.append(f.double())
                    support.append(z)
                batches.append(torch.cat(pred))
                notes.append(torch.cat(support))
            vec=center(torch.stack(batches,1))
            z=torch.stack(notes,1)
            err=norm(vec-y[:,None,None])
            assert torch.isfinite(err).all() and torch.isfinite(z).all()
            ii=torch.arange(N,device="cuda")
            for name,j in zip((*NAMES,"Diameter"),(*range(6),a)):
                e=err[ii,j]
                q=z[ii,j]
                for label,part in (("long",k<.1),("medium",(k>=.1)&(k<.5)),("short",k>=.5),("all",k>0.)):
                    mask=tt(part)
                    count=int(mask.sum())
                    assert count>0
                    def mean(v):return float(v[mask].mean())
                    def basis(v):return float(v[mask].sum()/den[mask].sum())
                    def feat(key):return q[:,EXTRAS.index(key)]
                    carrier=feat("carrier_weight")
                    mixture=feat("bundle_weight")
                    used=(carrier+mixture>.5)
                    accuracy=abs(torch.acos(phi)-w)<.002
                    row=dict(seed=slot,action=name,order=m,frequency=w,noise=s,wave=label,n=count,
                             mass=float(den[mask].sum()),clock=mean(accuracy.double()),coherent=mean(coherence),
                             single=mean(carrier),multi=mean(mixture),use=mean(used.double()),
                             wrong=mean((used&(e[:,1]>e[:,0])).double()),
                             identified_missed=mean((accuracy&(e[:,1]>.75*den)).double()),
                             missed_mass=basis(den*(accuracy&(e[:,1]>.75*den))),
                             oracle=basis(err[:,:,1].amin(1)),
                             matched=basis((err[:,:,1]*torch.nn.functional.one_hot(a,6).double().mean(0)).sum(1)))
                    out.append(dict(**row,**dict(zip(METHODS,(e[mask].sum(0)/den[mask].sum()).cpu().tolist()))))
            print("complete",slot,m,w,s,flush=True)
    f=dest/f"seed{slot}.csv"
    table(f,out)
    ar.put(f.with_suffix(".json"),dict(slot=slot,sha=ar.stamp(f),rows=len(out)))
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[3]),Path(sys.argv[1]),int(sys.argv[2]))
