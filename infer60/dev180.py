"""Development-only check using opened H173 cases."""
import sys,torch,numpy as np
from pathlib import Path
from . import engine180 as m,score173 as s,report150 as r
from .design80 import ctr,rms
from .registry import table,ar,save
from .report69 import archive


@torch.no_grad()
def evaluate(root,home,i):
    tic=lambda:s.p.f.b.clock("cuda")
    start=s.p.f.b.timecheck()
    p="Burgers"
    h,q=s.D.get(home,p,14)
    y=ctr(s.gpu(s.truth(home,p,14)))
    result=[]
    for j,(a,b) in enumerate(((0,67),(67,134),(134,200))):
        ix=slice(a,a+16)
        u,d=[torch.cat(v)for v in zip(*(m.solve(h[jj:jj+4],q[jj:jj+4],mode=i)for jj in range(a,a+16,4)))]
        err=(rms(u-y[ix]).sum()/rms(y[ix]).sum())
        y0=d.flatten(0,1)
        line=torch.bincount(y0[:,0].long(),minlength=4).tolist()
        print(p,j,line,*[round(float(v),7)for v in (err,*y0.median(0).values[1:9],tic()-start)],flush=True)
        for c in range(len(u)):
            for t in range(2):
                z=d[c,t]
                result.append(dict(panel=p,regime=j,slot=i,real=c,request=t,
                        loss=float(rms(u[c,t]-y[ix][c,t])),scale=float(rms(y[ix][c,t])),
                        **{"d"+str(k):float(v)for k,v in enumerate(z)}))
    table(root/f"rows{i}.csv",result)
    print("end",i,flush=True)


def summary(root,home):
    rows=[v for j in range(8)for v in r.read(root/f"rows{j}.csv")]
    table(root/"all.csv",rows)
    for p in range(8):
        for j in range(3):
            part=[v for v in rows if int(v["slot"])==p and int(v["regime"])==j]
            med=lambda t:np.median([float(z[t])for z in part])
            add=lambda t:sum(float(z[t])for z in part)
            print(p,j,np.bincount([int(float(v["d0"]))for v in part],minlength=4).tolist(),
                  round(add("loss")/add("scale"),7),*[round(med("d"+str(j)),7)for j in (1,2,3,4,7,8)])
    archive(home,root,["all.csv"],"pack180_")


if __name__=="__main__":
    folder,path,i=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(path))
    else:evaluate(Path(folder),Path(path),int(i))
