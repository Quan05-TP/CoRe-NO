"""H234. Blind multi-ball feasibility diagnostics, no evaluation outcomes.

For every nonnegative unit-sum w and every trial point x,
  V_w / E_w[r^2] <= tau^2 <= max_i ||x-c_i||^2 / r_i^2
in RMS units. An inconclusive bracket remains inconclusive.
"""
from pathlib import Path
import sys,numpy as np,torch
from . import predict233 as a,select233 as rule,bank232 as z,geometry220 as g,report150 as rep
from .registry import ar,table,save,SLOTS
from .report69 import archive
from .design80 import rms,ctr
LOCK="fb05004f67a1b5cf38706b81b984bb96df86dd4bd533ec64e0ee238c2ebfe756"
STAGE="compat234a"
EPS=1.e-7
CYCLES=112


def bracket(points,r,mask,cycles=CYCLES):
    # Pairwise (away-step) Frank-Wolfe on variance minus a trial scale
    # times the average squared radius. Initial points based on the
    # worst pair. Normalize by minimum admitted radius for stability.
    assert mask.any(1).all()
    n,k=mask.shape
    scale=r.masked_fill(~mask,torch.inf).amin(1,True)
    rr=r/scale
    rr=rr.masked_fill(~mask,1.)
    t=torch.arange(n,device=r.device)
    x0=points[t,mask.long().argmax(1)]
    v=((points-x0[:,None])/scale[:,:,None]).masked_fill(~mask[:,:,None],0.)
    d=(v[:,:,None]-v[:,None,:]).square().mean(-1)
    pair=d/(rr[:,:,None]+rr[:,None,:]).square()
    pair=pair.masked_fill(~(mask[:,:,None]&mask[:,None,:]),0.)
    low,choice=pair.flatten(1).max(1)
    original=low.clone()
    i,j=choice//k,choice%k
    i=torch.where(low>0,i,mask.long().argmax(1))
    j=torch.where(low>0,j,i)
    h=rr[t,i]/(rr[t,i]+rr[t,j])
    w=torch.zeros_like(r)
    w[t,i]=1.-h
    w[t,j]+=h
    b=rr.square()
    high=torch.full_like(low,torch.inf)
    for it in range(cycles+1):
        # Mean as a trial point. The lower bound is valid for any
        # simplex weights and need not be optimal.
        ctr0=(v*w[:,:,None]).sum(1)
        dv=(v-ctr0[:,None]).square().mean(2)
        ratio=(w*dv).sum(1)/(w*b).sum(1)
        low=torch.maximum(low,ratio)
        upper=(dv/b).masked_fill(~mask,0.).amax(1)
        high=torch.minimum(high,upper)
        if it==cycles:break
        # Variable threshold close to the current lower bound.
        residual=dv-ratio[:,None]*b
        i=residual.masked_fill(~mask,-torch.inf).argmax(1)
        j=residual.masked_fill(w<=0.,torch.inf).argmin(1)
        step=((residual[t,i]-residual[t,j])/(2.*d[t,i,j]).clamp_min(1.e-30)).clamp_min(0.)
        step=torch.minimum(step,w[t,j])*(i!=j)
        w[t,i]+=step
        w[t,j]-=step
    assert (w.sum(1)-1.).abs().max()<1.e-10 and w.min()>=0
    assert (low-high<=1.e-9*(high+1.)).all()and high.isfinite().all()
    return torch.stack((original,low,high),-1).clamp_min(0.).sqrt()


def fixtures():
    # An equilateral triangle at side 1.9 admits every pair but has
    # no common point within one unit of the three vertices.
    s=torch.tensor([0.,1.5,1.9,2.,2.5],device="cuda",dtype=torch.double)
    x=torch.tensor([[0.,0.],[1.,0.],[.5,3.**.5/2]],device="cuda",dtype=torch.double)
    x=x[None]*s[:,None,None]*2.**.5
    r=torch.ones(5,3,device="cuda",dtype=torch.double)
    mask=r.bool()
    v=bracket(x,r,mask)
    torch.testing.assert_close(v[:,0],s/2.)
    torch.testing.assert_close(v[:,1],s/3.**.5)
    torch.testing.assert_close(v[:,2],s/3.**.5)
    mask[:,1]=False
    r[:,0]=.5
    v=bracket(x,r,mask)
    torch.testing.assert_close(v,(s/1.5)[:,None].expand(-1,3))
    mask[:,0]=False
    assert bracket(x,r,mask).abs().max()<1.e-14
    return True


def path(root,i,clk,k):return root/f"{k}_{clk}_{i}.npz"


@torch.no_grad()
def run(root,home,i):
    z.p.b.timecheck()
    assert fixtures()
    doc=z.load(home/a.STAGE,LOCK)
    bank=z.load(home/z.STAGE,a.BANK)
    rows=[]
    for k in a.PANELS[i:]+a.PANELS[:i]:
        dat,_,_,_=z.read(home,k,bank)
        v=ctr(dat[1])
        valid=dat[2]
        for clk in a.CLOCKS:
            data=a.read(home/a.STAGE,doc,i,clk,k)
            q=lambda key:torch.as_tensor(data[key],device="cuda").flatten(0,1)
            r=q("radii")/q("stats")[:,10:11]
            m=q("accepted")
            possible=(r<=r.masked_fill(~valid,torch.inf).amin(1,True)*2.)&valid
            assert (m<=possible).all()
            vals=[]
            for label,mask in (("admitted",m),("before",possible)):
                cur=bracket(v,r,mask)
                pairs,lo,hi=cur.T
                if label=="admitted":assert pairs.max()<=1.+EPS
                flag=lo>1.+EPS
                yes=hi<=1.+EPS
                rows.append(dict(slot=i,panel=k,clock=clk,set=label,count=len(v),mean_count=float(mask.sum(1).double().mean()),
                    pair=int((pairs>1.+EPS).sum()),infeasible=int(flag.sum()),feasible=int(yes.sum()),
                    extra=int(((pairs<=1.+EPS)&flag).sum()),unclear=int((~(flag|yes)).sum()),max_gap=float((hi-lo).max()),
                    max_low=float(lo.max()),mean_low=float(lo.mean()),mean_high=float(hi.mean())))
                vals.append(cur)
            f=path(root,i,clk,k)
            sha=save(f,bracket=torch.stack(vals,1).reshape(-1,2,2,3).cpu().numpy())
            ar.put(f.with_suffix(".json"),dict(sha=sha,lock=LOCK))
        print(k,rows[-2]["extra"],rows[-1]["extra"],flush=True)
    table(root/f"stats{i}.csv",rows)
    print("end",i,flush=True)


def seal(root,home):
    series=[r for i in SLOTS for r in rep.read(root/f"stats{i}.csv")]
    assert len(series)==736
    table(root/"stats.csv",series)
    out={}
    for k in a.PANELS:
        for i in SLOTS:
            for clk in a.CLOCKS:
                f=path(root,i,clk,k)
                item=ar.get(f.with_suffix(".json"))
                assert item["lock"]==LOCK and ar.stamp(f)==item["sha"]
                out[f.name]=item["sha"]
    ar.put(root/"sealed.json",dict(files=out,decision=LOCK,stats=ar.stamp(root/"stats.csv")))
    for s in ("before","admitted"):
        t=[r for r in series if r["set"]==s]
        print(s,{j:sum(int(r[j])for r in t)for j in ("count","infeasible","pair","extra","unclear")})
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json","stats.csv"],"pack234_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
