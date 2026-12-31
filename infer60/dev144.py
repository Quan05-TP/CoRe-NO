"""Carbon proposal, strict deletion checks and exact diagnostic bounds."""
import sys,time,torch,csv,numpy as np
from pathlib import Path
from . import orbit144 as m,dev141 as d,batch141 as b
from .registry import ar,table,save
from .report69 import archive
from .design80 import ctr,rms


def verify(h,q,g,prior):
    x,y=m.l.gather(h,g)
    phi=m.dictionary(x[:,:,0],g,prior[:,:20])[:,:,:5]
    residual=ctr(y-prior[:,:20])
    a=m.solve(phi,residual,g)
    damaged=phi.clone()
    r=residual.clone()
    damaged[:,:5]*=10.
    r[:,::5]*=-4.
    z=m.solve(damaged,r,g)
    # Row 0 and time 0 are both forbidden for the first omitted unit.
    for u,v in zip(a,z):
        torch.testing.assert_close(u[:,1],v[:,1],atol=1.e-11,rtol=1.e-10)
    dot=lambda x,y:(x*y).mean(-1)
    pred,diag=m.core(h,q,g,prior,True)
    alt,test=m.core(h[:3]*-4.,q[:3,:1]*-4.,g,prior[:3,:21]*-4.,True)
    torch.testing.assert_close(-4*pred[:3,:1],alt,atol=1.e-11,rtol=4.e-7)
    torch.testing.assert_close(test,diag[:3],atol=1.e-9,rtol=4.e-7)
    assert torch.count_nonzero(m.solve(phi*0.,residual*0.,g)[0])==0
    return float((alt+4*pred[:3,:1]).abs().max())


@torch.no_grad()
def run(root,home,i):
    start=b.timecheck()
    out=[]
    items=[]
    for p,g,h,q,y in b.old_rows(home,"cuda"):
        ref=b.frozen.read(home/"prior119a",p,g,i).to("cuda")
        audit=verify(h[:6],q[:6],g,ref[:6])
        estimates,stats=m.core(h,q,g,ref,True)
        f=root/f"{p}_{g}_{i}.npz"
        sha=save(f,v=estimates.cpu().numpy(),stats=stats.cpu().numpy())
        ar.put(f.with_suffix(".json"),dict(identity=[p,g,i],sha=sha))
        scores=d.score(p,g,y,estimates,m.NAMES,i)
        out.extend(scores)
        diff=rms(y-ref[:,20:])-rms(y-estimates[:,:,0])
        items.append(dict(panel=p,gap=g,slot=i,audit=audit,n=len(h),
              positive=float((stats[:,0]>stats[:,1]).double().mean()),on=float(stats[:,-1].mean()),
              held=float(stats[:,3].mean()),response=float(diff.sum()/rms(y).sum()),
              hurt=float((diff.sum(1)<-1.e-9*rms(y).sum(1)).double().mean())))
        print(p,g,i,*[round(s["error"],7)for s in (scores[0],scores[3],scores[-1])],
              round(items[-1]["on"],4),flush=True)
    table(root/f"slot{i}.csv",out)
    table(root/f"diag{i}.csv",items)
    print("done",i,len(out),round(time.monotonic()-start,3),flush=True)


def reduce(root,home):
    def read(name):
        with (root/name).open()as f:return list(csv.DictReader(f))
    results=sum([read(f"slot{i}.csv")for i in range(8)],[])
    audit=sum([read(f"diag{i}.csv")for i in range(8)],[])
    lines=[]
    for key in m.NAMES:
        rows=[]
        for group,names in (("sim",b.dev.SIM),("public",b.dev.REAL),("challenge",b.VALID)):
            for g in (14,4):
                x=[float(v["error"])for v in results if v["method"]==key and
                           v["panel"]in names and int(v["gap"])==g]
                assert len(x)==8*len(names)
                lines.append(dict(method=key,gap=g,group=group,error=np.mean(x)))
                rows.append(round(np.mean(x),6))
        print(key,*rows)
    for p in b.dev.REAL+b.VALID:
        x=[v for v in audit if v["panel"]==p and v["gap"]=="14"]
        print(p,*[round(np.mean([float(v[k]) for v in x]),6)for k in ("positive","on","held","response","hurt")])
    table(root/"mean.csv",lines)
    table(root/"full.csv",results)
    table(root/"audit.csv",audit)
    archive(home,root,["mean.csv","full.csv","audit.csv"],"pack144_")


if __name__=="__main__":
    job,home,i=sys.argv[1:]
    if i=="summary":reduce(Path(job),Path(home))
    else:run(Path(job),Path(home),int(i))
