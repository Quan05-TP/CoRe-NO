"""Audit nested corner holdouts and test innovations on opened studies."""
from pathlib import Path
import sys,torch,time,numpy as np
from . import innovation81 as a,layout74 as l,opened80 as o
from .registry import ar,table,save

NAMES=("Base",)+tuple(k+z for k in ("Plus","Adapt","Minus","Small")for z in a.FEATURES)+(
      "Soft","Pure79","Round","Now","History")


def check(h,q,g):
    u=a.replay(h,q,g)
    x=h.clone()
    _,ix,iy=l.past(g)
    delta=h.std()*2.+.125
    ids=np.union1d(ix[0:5].flatten(),iy[:5].flatten())
    x[:,ids]=x[:,ids].roll(3,1)-delta
    # The retained training responses for a trial cannot change.
    y=a.base(h,q,g)[-1][:,0]
    z=a.base(x,q,g)[-1][:,0]
    torch.testing.assert_close(y,z,atol=2.e-11,rtol=2.e-9)
    # Stronger check, modifying hidden center answers only. The full
    # held-out prediction must stay unchanged up to roundoff.
    x=h.clone()
    x[:,iy[:5].flatten()]+=delta
    v=a.replay(x,q,g)
    for j in (4,5):torch.testing.assert_close(u[1][j][:,:5],v[1][j][:,:5],atol=3.e-10,rtol=2.e-8)
    w=a.replay(h[:1],q[:1,:1],g)
    torch.testing.assert_close(u[0][:1,:1],w[0],atol=1.e-8,rtol=2.e-7)


@torch.no_grad()
def run(dest,home,limit,device,slot=0,parts=1):
    torch.set_num_threads(4 if device=="cpu"else 1)
    start=time.time()
    rows=[]
    for j,(p,d,g,h,q,y)in enumerate(o.studies(home,(14,4),device,limit or None)):
        if j%parts!=slot:continue
        if j<2:check(h[:2],q[:2],g)
        raw=[a.replay(u,z,g)for u,z in zip(h.split(12),q.split(12))]
        out=torch.cat([x[0]for x in raw])
        assert out.isfinite().all()and out.size(-2)==len(NAMES)
        err=o.ratios(out,y,True)
        print(p,g,len(h)," ".join(f"{i:.5f}"for i in err[:8]),
              NAMES[np.argmin(err)],round(min(err),5),round(time.time()-start,2),flush=True)
        for name,val in zip(NAMES,err):rows.append(dict(panel=p,gap=g,n=len(h),name=name,error=val))
        if not limit:
            f=dest/(p+str(g)+".npz")
            more=dict(zip(("cur","cost","avg","ref","past","original","gate"),
                          [torch.cat(a)for a in zip(*[x[1]for x in raw])]))
            sha=save(f,**{k:v.cpu().numpy()for k,v in dict(out=out,y=y,**more).items()})
            ar.put(f.with_suffix(".json"),dict(sha=sha,count=len(h)))
    table(dest/f"summary{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":
    dest,home,n,device,*opt=sys.argv[1:]
    run(Path(dest),Path(home),int(n),device,*map(int,opt))
