"""Challenge single-query temporal translation under spatial exclusion."""
import time,sys,torch
from pathlib import Path
from . import opened80 as dev,fil120 as m
from .registry import ar,save,table


@torch.no_grad()
def run(home,dst,i,total):
    torch.set_num_threads(1)
    start=time.time()
    rows=[]
    tests=[]
    for j,(n,d,g,h,q,y)in enumerate(dev.studies(home,device="cpu")):
        if (j//2)%total!=i:continue
        print("begin",n,g,i,len(h),len(q[0]),flush=True)
        f=dst/f"{n}{g}.npz"
        a,b,t,r=m.apply(h,q,g)
        if len(tests)<8:
            # Replacing excluded measurements cannot influence the
            # predicted contrast of the sites in the held-out side.
            lib=m.bank(g,h.device)
            first=h[:2]
            packet=q[:2,:1]
            _,_,_,lo,hi=m.net.keys(g,h.device)
            for idx,(_,tar)in enumerate(m.sides(g)):
                mod=packet.clone()
                mod[...,hi[tar]]+=1.
                mod[...,lo[tar]]-=.5
                tog=tar[tar<9]
                mod[...,tog]-=1.
                replay=lib.predict(first,mod)[2][:,:,idx]
                ref=t[:2,:1,idx]
                u=ref.abs().max().clamp_min(1.e-20)
                diff=float((replay-ref).abs().max()/u)
                assert diff<1.e-5,diff
                tests.append(dict(panel=n,gap=g,side=idx,relative=diff))
        sh=save(f,pred=a.numpy(),info=b.numpy(),test=t.numpy(),label=r.numpy())
        ar.put(f.with_suffix(".json"),dict(panel=n,gap=g,sha=sh,names=m.MODE))
        error=dev.ratios(a,y,True)
        external=(dev.norm(t-r[...,None,:]).sum((0,1,2))/dev.norm(r).sum()).tolist()
        val=dev.norm(dev.ctr(y))
        w=val/val.sum()
        num=dev.norm(dev.ctr(a)-dev.ctr(y)[:,:,None])
        stat=(w[...,None]*b).sum((0,1))
        for k,key in enumerate(m.MODE):
            rows.append(dict(panel=n,gap=g,arm=key,error=error[k],
               external=external[k-1]if 1<=k<=12 else "",
               **{a:float(stat[c])for c,a in enumerate(m.INFO)}))
        print(n,g,i," ".join("%.5f"%error[k]for k in (0,1,2,3,4,6,11)),
              round(time.time()-start),flush=True)
    table(dst/f"score{i}.csv",rows)
    table(dst/f"check{i}.csv",tests)
    print("end",i,flush=True)


if __name__=="__main__":
    job,path,i,t=sys.argv[1:]
    run(Path(path),Path(job),int(i),int(t))
