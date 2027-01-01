"""Full replay of the opened four H173 panels. No reserve inputs."""
import sys,torch,numpy as np
from pathlib import Path
from . import engine183 as m,score173 as s,report150 as r
from .design80 import ctr,rms
from .registry import table,ar,save
from .report69 import archive


@torch.no_grad()
def evaluate(root,home,i):
    tic=lambda:s.p.f.b.clock("cuda")
    start=s.p.f.b.timecheck()
    result=[]
    for p in ("Heat","Reaction","Navier","Burgers"):
        p0=s.D.PARTS.index(p)
        h,q=s.D.get(home,p,14)
        y=ctr(s.gpu(s.truth(home,p,14)))
        for j,(a,b) in enumerate(((0,67),(67,134),(134,200))):
            ix=torch.arange(a+i,b,8,device=h.device)
            u,d=m.solve(h[ix],q[ix])
            loss=rms(u-y[ix][:,:,None])
            scale=rms(y[ix])
            err=loss.sum((0,1))/scale.sum()
            line=torch.bincount(d[...,0].flatten().long(),minlength=4).tolist()
            print(p,j,line,*[round(float(v),7)for v in (*err[:4],tic()-start)],flush=True)
            for c in range(len(u)):
                for t in range(2):
                    z=d[c,t]
                    result.append(dict(panel=p,regime=j,slot=i,real=int(ix[c]),request=t,
                        scale=float(scale[c,t]),**dict(zip(m.VIEW,loss[c,t].tolist())),
                        **dict(zip(m.INFO,z.tolist()))))
        if not i and p=="Reaction":
            v,z=m.solve(h[ix],q[ix].flip(1))
            torch.testing.assert_close(v.flip(1),u,rtol=1.e-7,atol=1.e-9)
    table(root/f"rows{i}.csv",result)
    print("end",i,flush=True)


def summary(root,home):
    rows=[v for j in range(8)for v in r.read(root/f"rows{j}.csv")]
    assert len(rows)==1600
    out=[]
    for num,p in enumerate(s.D.PARTS):
        for j in (0,1,2,-1):
            part=[v for v in rows if v["panel"]==p and (j<0 or int(v["regime"])==j)]
            med=lambda t:np.median([float(z[t])for z in part])
            add=lambda t:sum(float(z[t])for z in part)
            z=dict(panel=p,regime=j,n=len(part),match=sum(int(float(v["family"]))==num for v in part),
                   clock=sum(int(float(v["age"]))==13+int(v["request"]) for v in part),
                   **{k:add(k)/add("scale")for k in m.VIEW},**{k:med(k)for k in m.INFO})
            out.append(z)
            print(p,j,z["match"],z["clock"],*[round(z[k],7)for k in (*m.VIEW[28:],"LocalScore","SmoothPrior","Current","Equal")])
    table(root/"stats.csv",out)
    archive(home,root,["stats.csv"],"pack183_")


if __name__=="__main__":
    folder,path,i=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(path))
    else:evaluate(Path(folder),Path(path),int(i))
