"""Direct numerical checks of recovery statements, no public inputs."""
from pathlib import Path
import sys,torch,numpy as np
from scipy.optimize import linprog
from . import rule84 as r,witness84 as side,probe85 as short,recover80 as sim
from .registry import table


def moments(rng,i):
    # Rank-deficient designs occur intentionally. Form the best model by
    # least squares without constructing any covariance inverse.
    k=4+i%16
    level=rng.normal(size=(65,k))
    y0=rng.normal(size=(k,16))
    D=level@rng.normal(size=(k,3+i%6))
    M=level@rng.normal(size=(k,11))
    Y=level@y0
    Y=Y-Y.mean(1,keepdims=True)
    U=M-D@np.linalg.lstsq(D,M,rcond=1.e-9)[0]
    R=Y-D@np.linalg.lstsq(D,Y,rcond=1.e-9)[0]
    C=R.T@U/65.
    S=U.T@U/65.
    if np.linalg.norm(U)<1.e-10:
        U=np.zeros_like(U)
        C=np.zeros_like(C)
        S=np.zeros_like(S)
    B=C@np.linalg.pinv(S,rcond=1.e-10)
    best=U@np.linalg.lstsq(U,R,rcond=1.e-9)[0]
    shift=rng.normal(size=B.shape)
    val=lambda x:np.square(x).sum()/65.
    energetic=np.trace(C@B.T)
    d0=abs(val(R)-val(R-best)-energetic)
    d1=abs(val(R)-val(R-U@(B+shift).T)-energetic+np.trace(shift@S@shift.T))
    return max(d0,d1)/max(1.,val(R)),np.linalg.norm(best-U@B.T)/max(1.,np.linalg.norm(R))


def robust(rng,i):
    # Independent NumPy calculation followed by LP over corner masses.
    h=rng.normal(size=(20,4,16))
    a=rng.normal(size=(4,16))
    y=rng.normal(size=(20,16))
    if i%3==0:y+=h[:,0]
    if i%5==0:h[:5,0]=h[:5,3]
    if i%13==0:a[:3]=a[3]
    if i%11==0:a[1]=a[3]+1.e-8
    x=rng.exponential(size=(2,20))
    t=rng.random()
    v=lambda z:torch.as_tensor(z,dtype=torch.double)
    q,g,_,_,_,curve,_=r.certify(v(h)[None,None],v(a)[None,None],
        v(x[0])[None,None],v(x[1])[None,None],v(y)[None],v([[t]]))
    err=0.
    rms=lambda z:np.linalg.norm(z,axis=-1)/4.
    for j in range(3):
        d=h[:,j]-h[:,3]
        reference=y-h[:,3]
        w=x*rms(d)
        w=w/w.sum(1,keepdims=True).clip(min=1.e-24)
        weights=.7*w[1]+.3*w[0]
        group=weights.reshape(4,5).sum(1)
        rho=.18+.38*(1.-t)
        eps=.008+.095*(1.-t)
        prices=[]
        for step in r.LEVEL:
            effect=(rms(reference)-rms(reference-step*d))/rms(d).clip(min=1.e-16)
            p=(weights*effect).reshape(4,5).sum(1)/group.clip(min=1.e-26)
            obj=np.r_[p,-step]
            lo=(1.-eps)*(1.-rho)*group
            ans=linprog(obj,A_eq=np.ones((1,5)),b_eq=np.array([1.]),
                        bounds=[(u,None)for u in lo]+[(eps,eps)],method="highs")
            assert ans.success
            prices.append(ans.fun)
        shift=rms(a[j]-a[3])
        value=max(prices)*shift if shift>1.e-6 else 0.
        gap=max(abs(value-float(g[0,0,j])),max(abs(np.asarray(prices)-curve[0,0,j].numpy())))
        err=max(err,gap)
    return float(err)


def probe(test,g,mode):
    h,x,*_=sim.render(0,g,"cpu",count=2)
    before,z,s=test.trial(h,x,g)
    it=test.layout(g,h.device)
    keep=it[3].numpy()
    low,high=test.tr.n.keys(g,x.device)[-2:]
    grid=np.r_[np.arange(9),low.numpy(),high.numpy()]
    for i,idx in enumerate(keep):
        allowed=np.r_[idx[:6],low[idx].numpy(),high[idx].numpy()]
        block=np.setdiff1d(grid,allowed)
        new=x.clone()
        new[...,block]+=1000.
        out,y,_=test.trial(h,new,g)
        assert torch.equal(before[:,:,i],out[:,:,i])
    return len(keep)


def run(dest):
    torch.set_num_threads(3)
    rng=np.random.default_rng(8420573)
    results=[]
    for i in range(64):
        p,q=moments(rng,i)
        v=robust(rng,i)
        results.append(dict(trial=i,identity=p,fit=q,program=v))
    table(dest/"verify.csv",results)
    for k in ("identity","fit","program"):
        top=max(r[k]for r in results)
        print(k,top,flush=True)
        assert top<2.e-7
    check=[]
    for g in (14,4):
        for j,m in enumerate((side,short)):
            n=probe(m,g,j)
            check.append(dict(gap=g,task=m.__name__,deletions=n,changes=0))
            print(g,m.__name__,n,flush=True)
    table(dest/"retained.csv",check)
    print("end",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
