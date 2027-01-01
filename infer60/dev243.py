"""H243. Open development controls and numerical audits."""
from pathlib import Path
import torch,numpy as np,sys
from . import cross243 as w,predict201 as p,score235 as s,report150 as rep
from .registry import ar,table,save,SLOTS
from .report69 import archive
from .design80 import ctr,rms
STAGE="dev243c"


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
    geo=w.details(h.device,n)
    lo,hi,ix,ids=geo[1],geo[2],geo[9],geo[12]
    late=q[...,lo].double()
    inc=q[...,hi].double()-late
    back=late[:,:,:9]-q[:,:,:9].double()
    packet=torch.cat([late,inc,back],2)
    c,odd,even,zero,base,nug,*_=w.spectrum(h,n)
    cov=w.spatial(.34*c+.41*odd+.23*even+.02*zero,ix)
    sigma=nug+1.e-8
    scales=(base[:,None]*torch.stack([w.fault(r)for r in (late,inc,back)],2)).sqrt()
    X=packet/scales[:,:,ids[:75]]
    Y,E,*_=w.solve_system(cov,X,sigma,geo)
    # Explicitly refit the linear predictor for three removed groups.
    def check(m):
        op=geo[11][:75]
        K=cov[:,:75,:75]+torch.diag_embed(sigma[:,ids[:75]])
        R=torch.linalg.inv(K)
        P=R-R@op@torch.linalg.inv(op.T@R@op)@op.T@R
        group=geo[10][int(m>=9)][m if m<9 else m-9]
        mask=torch.ones(75,device=h.device,dtype=torch.bool)
        mask[group]=False
        B=op[mask]
        Q=torch.linalg.inv(K[:,mask][:,:,mask])
        F=K[:,group][:,:,mask]
        H=F@Q+(op[group]-F@Q@B)@torch.linalg.inv(B.T@Q@B)@B.T@Q
        residual=X[:,:,group]-X[:,:,mask]@H.mT
        ref=torch.linalg.solve(P[:,group][:,:,group],(X@P)[:,:,group].mT).mT
        return float(((ref-residual).abs()/(1.+residual.abs())).max())
    err=max(check(t)for t in (1,12,30))
    assert err<2.e-6,err
    return err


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
               deletion=demo,cv=float(inf[:,:,j,0].median()),scale=float(inf[:,:,j,5].median())))
        print(k,*["%.6g"%float(err[j])for j in (0,1,4,5,7,10)],w.MODES[int(err.argmin())],float(err.min()),flush=True)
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
        print(i,[(k,round(avg[k],6))for k in ("Dynamic","Static","Reversed","SeparatePSD",min(avg,key=avg.get))])
    print("deletion",max(float(r["deletion"])for r in rows),"errors",sum(int(r["failed"])for r in rows[::len(w.MODES)]))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["stats.csv","sealed.json"],"pack243_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
