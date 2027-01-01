"""192. H185 development-only stress of input isolation and numerics, with full readout."""
from pathlib import Path
import sys,time,torch,numpy as np
from . import predict185 as h,score173 as s,report150 as r
from .registry import ar,table,save
from .report69 import archive
from .design80 import ctr,rms


@torch.no_grad()
def run(root,home,index):
    tick=lambda:h.p.f.b.clock("cuda")
    h.p.f.b.timecheck()
    rows=[]
    for k in ("Heat","Reaction","Navier","Burgers"):
        x,y=s.D.get(home,k,14)
        target=s.gpu(s.truth(home,k,14))
        sel=torch.arange(index,200,8,device=x.device)
        x=x[sel]
        y=y[sel]
        t=ctr(target[sel])
        k0=tick()
        for j in range(3):
            if j==1:
                q=y.flip(1).clone()
                q[:,0]=q[:,0]*(-.8)+.02
            elif j==2:
                gen=torch.Generator(device=x.device).manual_seed(1871500+index)
                q=y+.0001*y.std((1,2))[:,None,None]*torch.randn(y.shape,device=y.device,generator=gen,dtype=y.dtype)
            else:q=y
            a,z=h.n.solve(x,q)
            b,u=h.w.solve(x,q)
            p,g=h.combine(a,z,b,u)
            if j==0:
                keep=p.clone()
                weight=g.clone()
                best=rms(t-p[:,:,0])
                scale=rms(t)
                fixed=rms(t-p[:,:,h.NAMES.index("NoAdapt185")])
            elif j==1:
                delta=(p[:,1]-keep[:,0]).abs()
                gap=(g[:,1]-weight[:,0]).abs()
                torch.testing.assert_close(p[:,1],keep[:,0],atol=1.e-10,rtol=1.e-8)
                torch.testing.assert_close(g[:,1],weight[:,0],atol=1.e-10,rtol=1.e-8)
            else:
                noisy=rms(t-p[:,:,0])
                rows.append(dict(panel=k,slot=index,records=len(x),scale=float(scale.sum()),loss=float(best.sum()),
                    fixed=float(fixed.sum()),noisy=float(noisy.sum()),seconds=tick()-k0,
                    change=float(delta.max()),gate=float(gap.max()),access=len(sel)))
        print(k,index,rows[-1],flush=True)
    table(root/f"check{index}.csv",rows)
    print("end",index,flush=True)


def summary(root,home):
    rows=[u for j in range(8)for u in r.read(root/f"check{j}.csv")]
    out=[]
    for p in s.D.PARTS:
        z=[t for t in rows if t["panel"]==p]
        total=lambda name:sum(float(t[name])for t in z)
        assert len(z)==8 and total("records")==200
        line=dict(panel=p,n=int(total("records")),**{k:total(k)/total("scale")for k in ("loss","fixed","noisy")},
            change=max(float(q["change"])for q in z),gate=max(float(q["gate"])for q in z),seconds=total("seconds"))
        print(line)
        out.append(line)
    table(root/"stats.csv",out)
    table(root/"checks.csv",rows)
    archive(home,root,["stats.csv","checks.csv"],"pack192_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    if i=="summary":summary(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
