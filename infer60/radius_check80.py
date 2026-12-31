"""Independent optimality check of the minimax response program."""
from pathlib import Path
import sys,numpy as np,torch
from scipy.optimize import minimize
from . import radius80 as r,opened80 as old
from .registry import ar,table


def solve(x,noise):
    x,r2=x.numpy(),noise.numpy()
    def e(v):return r2+((x-v[:-1])**2).mean(1)
    def f(v):return v[-1]
    def gap(v):return v[-1]-e(v)
    def derivative(v):
        return np.column_stack(((x-v[:-1])*2/x.shape[-1],np.ones(len(x))))
    z=np.append(x.mean(0),0.)
    z[-1]=e(z).max()
    result=minimize(f,z,jac=lambda v:np.eye(len(v))[-1],method="SLSQP",
        constraints=[dict(type="ineq",fun=gap,jac=derivative)],options=dict(ftol=1.e-12,maxiter=300))
    assert result.success and gap(result.x).min()>-1.e-7
    return float(e(result.x).max())


def check(out):
    rng=torch.Generator().manual_seed(81430)
    rows=[]
    for k in (1,2,4,12,24):
        x=torch.randn(96,k,16,generator=rng,dtype=torch.double)
        e=torch.rand(96,k,generator=rng,dtype=torch.double)
        x[0]*=0
        x[1]*=1.e-8
        e[2]*=0
        ref=torch.tensor([solve(a,b)for a,b in zip(x,e)],dtype=torch.double)
        for it in (8,48,256):
            y,lo,hi,prob=r.saddle(x,e,it)
            assert ((lo<=ref+1.e-7)&(hi>=ref-1.e-7)).all()
            assert (prob>=0.).all()and ((prob.sum(-1)-1.).abs()<1.e-8).all()
            delta=((hi-lo)/ref.clamp_min(1.e-10)).clamp_min(0.)
            rows.append(dict(candidates=k,it=it,tests=len(x),mean=float(delta.mean()),
                     maximum=float(delta.max()),p95=float(torch.quantile(delta,.95)),
                     lower=float((lo-ref).max()),upper=float((ref-hi).max())))
    table(out/"dual.csv",rows)
    print("checked",len(rows)*96,"families",len(rows))
    for t in rows[-3:]:print(t)


def trial(home,out):
    rows=[]
    for p,d,g,h,q,y in old.studies(home,(14,4),"cpu",24):
        (mu,low,high,n,w),obs=r.principal(g,h,q)
        assert low.isfinite().all()and high.isfinite().all()
        drift=(low-high).clamp_min(0.)
        sc=torch.maximum(low.abs(),high.abs()).clamp_min(r.EPS)
        print("dual violation",p,g,float(drift.max()),float((drift/sc).max()),
              float(sc.max()),flush=True)
        assert (drift/sc<1.e-10).all()
        err=r.norm(r.contract(y)-mu)
        base=r.norm(r.contract(y))
        z=high.sqrt().flatten()
        truth=err.flatten()
        from scipy.stats import spearmanr
        corr=spearmanr(z,truth)[0]
        gap=((high-low)/high.clamp_min(r.EPS)).clamp_min(0.)
        row=dict(p=p,gap=g,dual_violation=float((drift/sc).max()),err=float(err.sum()/base.sum()),mean_size=float(n.double().mean()),
                 gap95=float(torch.quantile(gap,.95)),corr=float(corr),
                 relative=float(z.sum()/truth.sum()),below=float((truth<=z).double().mean()))
        print(p,g,round(row["err"],4),round(row["relative"],3),round(row["corr"],3),flush=True)
        rows.append(row)
    table(out/"demo.csv",rows)


if __name__=="__main__":
    dest,path=sys.argv[1:]
    torch.set_num_threads(4)
    check(Path(dest))
    trial(Path(path),Path(dest))
    print("end",flush=True)
