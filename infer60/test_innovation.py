"""Brute-force deleted-observation identities and geometry checks."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure
from .innovation import index,covariance,linear,design,SPECS,Check,GAPS,CORE,WIDTH,ATTRS


def brute(a,spec,prev,diff):
    n=len(a)
    u,c,v=covariance(np.vstack((a,np.array(CORE)+.5)),spec)
    a0=u[:n,:n]+.0012*.4*np.eye(n)
    inv=np.linalg.inv(a0)
    g=inv-np.outer(inv.sum(0),inv.sum(1))/inv.sum()
    f=c[:,:n]@g@prev
    k=v-c[:,:n]@g@c[:,:n].T+np.outer(f,f)
    k[:n,:n]+=.0012*np.eye(n)
    def predict(ids,targets):
        q=k[np.ix_(ids,ids)]
        h=np.linalg.solve(q,np.column_stack((diff[ids],np.ones(len(ids)))))
        mu=h[:,0].sum()/h[:,1].sum()
        return mu+k[np.ix_(targets,ids)]@(h[:,0]-mu*h[:,1])
    y=predict(list(range(n)),list(range(n,n+16)))
    err=[]
    for j in range(n):
        sub=[k for k in range(n)if k!=j]
        err.append(diff[j]-predict(sub,[j])[0])
    return y-y.mean(),np.array(err)


@torch.no_grad()
def run(slot,dest):
    configure()
    check=Check().cuda()
    assert len(SPECS)==63
    rg=np.random.default_rng(121057+slot)
    worst=0.
    prior=0.
    for gap in GAPS:
        for j,z in enumerate(design(gap)):
            code=GAPS.index(gap)*6+j
            raw,a=index(z)
            n=len(a)
            x=rg.normal(size=(32,77)).astype("f")
            x[:,75:]=[code,1]
            x[0,:75]=0.
            x[1,:75]=1.
            x[2,:75]=rg.normal()
            p=torch.tensor(x,device="cuda")
            pred,f,std,r,err=check(p)
            assert f.shape==(len(p),len(SPECS),ATTRS)
            assert all(torch.isfinite(w).all()for w in (pred,f,std,r,err))
            assert pred[:3].abs().max()==0
            q=p.clone()
            q[:,:75]=-q[:,:75]
            out=check(q)
            for y,t,sign in zip((pred,f,std,r,err),out,(-1,1,1,1,-1)):
                torch.testing.assert_close(y,t*sign,rtol=2.e-6,atol=2.e-6)
            for sid in range(slot,len(SPECS),8):
                u,v=raw[:,:n]
                prev=x[3,u].astype("d")
                delta=(x[3,v]-x[3,u]).astype("d")
                noise=delta.std()
                prev=(prev-prev.mean())/prev.std()
                delta=(delta-delta.mean())/noise
                target,signed=brute(a,SPECS[sid],prev,delta)
                ref=pred[3,sid].cpu().numpy()/noise
                hold=err[3,sid,:n].cpu().numpy()
                worst=max(worst,float(abs(ref-target).max()))
                prior=max(prior,float(abs(hold-signed).max()))
                np.testing.assert_allclose(ref,target,rtol=.001,atol=.0006)
                np.testing.assert_allclose(hold,signed,rtol=.001,atol=.0012)
        print("complete",slot,gap,worst,prior,flush=True)
    print("end",slot,worst,prior,flush=True)


if __name__=="__main__":run(int(sys.argv[2]),Path(sys.argv[1]))
