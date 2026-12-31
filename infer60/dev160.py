"""Numerical and development audit of the robust correction and its assumptions."""
from pathlib import Path
import sys,numpy as np,torch
from . import hull160 as m,dev159 as d,report150 as r
from .registry import ar,save,table
from .design80 import ctr,rms,dot
from .report69 import archive


def claims(i):
    gen=torch.Generator(device="cuda").manual_seed(20260105+i)
    rand=lambda *s:torch.randn(*s,device="cuda",generator=gen,dtype=torch.double)
    center=ctr(rand(52,3,16))
    x=ctr(rand(52,3,24,16))*.45
    x[:30]+=center[:30,:,None]
    base=center*0.
    keep=rand(52,3,24)>.03
    keep[...,0]=True
    x[-1]=0.
    rho=rand(52,3).abs()*.2
    pred,foot,bound,width=m.direction(x,base,rho,keep)
    w=rand(52,3,24).masked_fill(~keep,-torch.inf).softmax(-1)
    delta=ctr(rand(52,3,16))
    delta=delta*(rho/rms(delta))[...,None]
    truth=(x*w[...,None]).sum(2)+delta
    proof=dot(truth-base,truth-base)-dot(truth-pred,truth-pred)-width.square()
    assert proof.min()>-1.e-10
    # Worst perturbation in the direction of the proposed correction.
    ix=dot(x,pred[:,:,None]).masked_fill(~keep,torch.inf).argmin(-1)
    worst=m.z.m.select(x,ix)-pred*(rho/rms(pred))[...,None]
    err=(dot(worst,worst)-dot(worst-pred,worst-pred)-width.square()).abs().max()
    assert err<1.e-9
    assert torch.all(foot<=bound+1.e-10)
    return dict(slot=i,worst=float(err),min_slack=float(proof.min()),gap=float((bound-foot).mean()))


@torch.no_grad()
def run(root,home,i):
    start=d.a.f.b.timecheck()
    scores=[]
    diag=[]
    test=claims(i)
    for p in (d.LABELS[i],d.sim.CASES[i]+"_6",d.sim.CASES[i]+"_14"):
        for g in (14,4):
            if p in d.LABELS:(h,q,prior,tr,bank),y=d.a.data(home,p,g)
            else:
                h,q,y,*_=d.sim.draw(i,g,int(p.split("_")[1]))
                h,q=h.float(),q.float()
                tr=d.a.f.b.c.linear(h,q,g).double()
                bank=d.a.f.b.kr.packet(h,q,g)[0].double()
                prior=d.a.f.b.valid_h53(d.a.f.b.frozen.p.anchor(home,0,"cuda"),h,q,g)
            path=home/d.ROOT/f"{p}_{g}.npz"
            meta=ar.get(path.with_suffix(".json"))
            cache=ar.load(path,meta["sha"])
            aa,bb=[torch.as_tensor(cache[k],device=h.device)for k in ("pred","stats")]
            # Shape of the instrumentation is the same for both splits.
            args=(h,q,g,prior,tr,bank,aa,bb)
            val,t=m.estimate(*args)
            same=d.spatial(prior,bank,g)
            target=val[:,:,m.ALL.index("Scale_Spatial")]
            torch.testing.assert_close(target,same,atol=1.e-9,rtol=1.e-5)
            for k in ("Adaptive","Conditional","Spatial"):
                u=val[:,:,m.ALL.index("Scale_"+k)]
                point=float(rms(u-y).sum()/rms(y).sum())
                z0=next(s["error"]for s in meta["scores"] if s["method"]==k)
                assert abs(z0-point)<1.e-8,(p,k,z0,point)
            # Delete query rows after first, including all cached quantities.
            if q.size(1)>1:
                shortened=[v[:,:21]for v in (prior,tr,bank)]
                alone=m.estimate(h,q[:,:1],g,*shortened,aa[:,:1],bb[:,:1])[0]
                torch.testing.assert_close(alone,val[:,:1],rtol=1.e-7,atol=1.e-9)
            diag.append(dict(panel=p,gap=g,**dict(zip(m.STATS,t.mean((0,1)).tolist()))))
            vals=d.a.d.score(p,g,y,val,m.ALL,0)
            scores.extend(vals)
            print(p,g,*(round(float(s["error"]),6)for s in vals[:4]),flush=True)
    for k,v in (("scores",scores),("diag",diag),("test",[test])):table(root/f"{k}{i}.csv",v)
    print("end",i,round(d.a.f.b.clock("cuda")-start,1),flush=True)


def summary(root,home):
    for name in ("diag","test","scores"):
        rows=[v for i in range(8)for v in r.read(root/f"{name}{i}.csv")]
        table(root/(name+".csv"),rows)
    assert len(rows)==48*len(m.ALL)
    agg=[]
    for g in (14,4):
        for a,b in (("Public",d.LABELS),("Narrow",[p+"_6"for p in d.sim.CASES]),("Broad",[p+"_14"for p in d.sim.CASES])):
            vals={}
            for k in m.ALL:
                x=[float(v["error"])for v in rows if v["gap"]==str(g) and v["method"]==k and v["panel"]in b]
                assert len(x)==8
                vals[k]=np.mean(x)
                agg.append(dict(group=a,gap=g,method=k,error=vals[k]))
            print(g,a,*[round(vals[k],7)for k in m.OPTIONS[:6]],min(vals,key=vals.get),round(min(vals.values()),7))
    table(root/"group.csv",agg)
    archive(home,root,["test.csv","diag.csv","scores.csv","group.csv"],"pack160_")


if __name__=="__main__":
    job,path,j=sys.argv[1:]
    if j=="summary":summary(Path(job),Path(path))
    else:run(Path(job),Path(path),int(j))
