"""H244. Open development controls and numerical audits."""
from pathlib import Path
import torch,numpy as np,sys
from . import evolve244 as w,predict201 as p,score235 as s,report150 as rep
from .registry import ar,table,save,SLOTS
from .report69 import archive
from .design80 import ctr,rms
STAGE="dev244a"


def test(h,q,n):
    # Reversing the request order and replacing the second packet must
    # leave the paired first prediction invariant.
    a,b=w.unroll(h,q,n)
    q1=q.clone()
    q1[:,1]=q[:,0]*.8
    u,v=w.unroll(h,q1,n)
    j,_=w.unroll(h,q.flip(1),n)
    diff=float(torch.maximum((u[:,0]-a[:,0]).abs().max(),(j.flip(1)-a).abs().max()))
    assert diff==0.,diff
    return diff


def file(root,k):return root/(k+".npz")


@torch.no_grad()
def run(root,home,i):
    p.b.timecheck()
    rows=[]
    for k in p.PARTS[i::8]:
        x,q,n,key=p.observed(home,k)
        truth,_,_=s.packet(home,k)
        errors=[]
        tick=lambda:p.b.clock("cuda")
        t=tick()
        z,inf,ok=w.safe(x,q,n,errors)
        elapsed=tick()-t
        if errors:print("failed",k,len(errors),errors[:2],flush=True)
        demo=test(x[:2],q[:2],n)
        dy=s.responses(truth)
        err=rms(ctr(s.expand(z,truth)-dy[:,:,None])).sum((0,1))/rms(ctr(dy)).sum()
        f=file(root,k)
        sha=save(f,pred=z.cpu().numpy(),info=inf.cpu().numpy(),valid=ok.cpu().numpy())
        ar.put(f.with_suffix(".json"),dict(sha=sha,source=key,errors=errors,methods=w.MODES,panel=k))
        for j,name in enumerate(w.MODES):
            rows.append(dict(panel=k,branch=name,n=len(x),seconds=elapsed,failed=len(errors),error=float(err[j]),
               isolation=demo,cv=float(inf[:,:,j,0].median()),scale=float(inf[:,:,j,5].median())))
        print(k,*["%.6g"%float(err[j])for j in (0,1,4,8,12,16)],w.MODES[int(err.argmin())],float(err.min()),flush=True)
    table(root/f"stats{i}.csv",rows)
    print("end",i,flush=True)


def seal(root,home):
    rows=[v for i in SLOTS for v in rep.read(root/f"stats{i}.csv")]
    inventory={}
    for k in p.PARTS:
        f=file(root,k)
        assert ar.get(f.with_suffix(".json"))["sha"]==ar.stamp(f)
        inventory[f.name]=dict(sha=ar.stamp(f),metadata=ar.stamp(f.with_suffix(".json")))
    ar.put(root/"sealed.json",dict(files=inventory,methods=w.MODES))
    table(root/"stats.csv",rows)
    for i,g in enumerate(s.SETS):
        avg={name:np.mean([float(r["error"])for r in rows if r["panel"]in g and r["branch"]==name])for name in w.MODES}
        print(i,[(k,round(avg[k],6))for k in ("Lift_Assim","Linear_Assim","Markov_Assim","Oscillator_Assim","Lift_Open",min(avg,key=avg.get))])
    print("isolation",max(float(r["isolation"])for r in rows),"errors",sum(int(r["failed"])for r in rows[::len(w.MODES)]))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["stats.csv","sealed.json"],"pack244_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
