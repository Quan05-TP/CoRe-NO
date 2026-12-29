"""Check prior, away from prior, and nonidentification without held-out access."""
import numpy as np
import sys
from pathlib import Path
import torch
from reach53.budget import configure
from .registry import table,CTRL
from .fit import load
from .phase_test import simulate
from .passage import states,norm,centered,projection,GAP,tt,plan,SPECS,BATCH,matrices,covariances
from .geometry import correct,NEW,FIELDS


@torch.no_grad()
def invariance(first,last,a):
    rng=np.random.default_rng(731+a)
    x=tt(rng.normal(size=(48,75)),"cuda")
    x[0]=1.
    x[1,:27]=5.
    x[2,27:]*=1.e10
    base=tt(rng.normal(size=(48,16)),"cuda")
    z,s=correct(x,base,first,last)
    assert torch.equal(z[:3,0],base[:3])
    q,t=correct(2.-3.*x,-3.*base,first,last)
    torch.testing.assert_close(z*(-3.),q,rtol=1.e-5,atol=1.e-6)
    torch.testing.assert_close(z.mean(-1),base.mean(1,True).expand(-1,len(NEW)),rtol=1.e-7,atol=1.e-6)
    # Changing another packet leaves the forecast unchanged.
    h=correct(x[6:7],base[6:7],first,last)[0]
    torch.testing.assert_close(h,z[6:7],rtol=1.e-6,atol=1.e-7)
    assert torch.isfinite(s).all()
    pred=tt(rng.normal(size=(155,16)),"cuda")
    center=tt(rng.normal(size=(155,16)),"cuda")
    truth=center+tt(rng.normal(size=(155,16))*.15,"cuda")
    radius=norm(center-truth)*1.01
    moved=projection(pred,center,radius)
    assert (norm(moved-truth)<=norm(pred-truth)+1.e-10).all()
    assert (norm(moved-center)<=radius+1.e-10).all()


def simulate_bank(a,seed,n=128):
    pts,h=matrices(GAP,a)
    rng=np.random.default_rng(seed)
    idx=[117,187,237,298,403,458]
    for j,k in enumerate(covariances(pts)):
        if j not in idx:continue
        y,V=np.linalg.eigh(k)
        assert y.min()>-1.e-8
        r=rng.normal(size=(n,len(k)))@(V*y.clip(min=0.)**.5).T
        target=r[:,91:]-r[:,75:91]
        for noise in (0.,.01,.1):
            val=r[:,:75]+rng.normal(size=(n,75))*noise
            obs=np.column_stack([val,np.full(n,12+a),np.ones(n)]).astype("f")
            yield str(j),noise,obs,target


@torch.no_grad()
def run(dest,slot,home):
    configure()
    assert torch.cuda.device_count()==1
    net,_=load(home/CTRL,slot,"Gradient","time")
    rows=[]
    rng=np.random.default_rng(3131+slot)
    for a in range(6):
        first,last=states(GAP,a,"cuda")
        invariance(first,last,a)
        def evaluate(group,noise,obs,y):
            v=torch.tensor(obs,device="cuda")
            target=centered(tt(y,"cuda"))
            base=net(v)
            pred,stats=correct(v[:,:75],base,first,last)
            methods=torch.cat([pred,base[:,None]],1)
            risk=norm(centered(methods.double())-target[:,None])
            score=(risk.sum(0)/norm(target).sum()).tolist()
            accepted=stats[:,0]>0.
            changed=accepted&(~stats[:,10].bool())
            yes=changed&(risk[:,0]<risk[:,-1])
            no=changed&(risk[:,0]>risk[:,-1])
            for name,e in zip(NEW+("Gradient",),score):
                def freq(w):return w.double().mean().item()
                rows.append(dict(group=group,noise=noise,action=a,seed=slot,method=name,
                          score=e,accepted=freq(accepted),changed=freq(changed),
                          helpful=freq(yes),harmful=freq(no)))
        for law in ("free","pair","ten","driven","rough"):
            obs,y=simulate(GAP,a,law,128)
            evaluate(law,0.,obs,y)
        for case in simulate_bank(a,715136+a):evaluate(*case)
        print("complete",slot,a,len(rows),flush=True)
    table(dest/f"guard{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
