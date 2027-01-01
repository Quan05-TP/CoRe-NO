"""Development-only baseline on new finite difference interventions."""
from pathlib import Path
import sys,torch,numpy as np
from . import simulate193 as d,report150 as r,predict190 as a,predict185 as h
from .registry import ar,table,save
from .report69 import archive
from .design80 import rms,ctr
KEY="ebfc653c5b842331ebbcfabe6dbe4a2e6eda02b9e3c2ea27989baf0a6272753e"


def get(home,i,root="sim193a",key=KEY):
    top=home/root
    assert ar.stamp(top/"checks.csv")==key
    v=r.read(top/"checks.csv")[i]
    k=d.CASES[i]
    assert v["panel"]==k
    obs=ar.load(top/(k+"_input.npz"),v["input"])
    cast=lambda x:torch.as_tensor(x,device="cuda")
    def truth():
        answer=ar.load(top/(k+"_response.npz"),v["response"])
        return [cast(answer[k]) for k in ("y","law","clock")]
    return cast(obs["h"]),cast(obs["q"]),truth


def metrics(x,y,names,k):
    assert x.ndim==4 and x.shape[3]==16 and x.shape[2]==len(names)
    if y.ndim==4:
        x=x[:,:,None].expand(-1,-1,2,-1,-1).flatten(1,2)
        y=y.flatten(1,2)
    a,b=ctr(x),ctr(y)
    base=rms(b).sum()
    loss=rms(a-b[:,:,None])
    full=rms(x-y[:,:,None])
    v=loss.sum((0,1))/base
    vv=full.sum((0,1))/rms(y).sum()
    stats=[]
    for j,name in enumerate(names):
        stats.append(dict(panel=k,method=name,shape=float(v[j]),full=float(vv[j]),mean=float(loss[:,:,j].mean())))
    return stats


@torch.no_grad()
def run(root,home,i):
    d.data.b.timecheck()
    x,q,truth=get(home,i)
    errors=[]
    z,t,u,g,valid=a.safe(x,q,errors,0)
    y,law,clock=truth()
    rows=metrics(z,y,h.NAMES,d.CASES[i])
    for row in rows:
        row.update(fail=len(errors),narrow=int((t[...,5]==clock).sum()),wide=int((u[...,5]==clock).sum()))
    if i==7:assert min(v["mean"]for v in rows)>.025-1.e-10
    table(root/f"base{i}.csv",rows)
    print("prior",rows[0],min(rows,key=lambda v:v["shape"]),flush=True)
    print("end",i,flush=True)


def collect(root,home):
    rows=[v for i in range(8)for v in r.read(root/f"base{i}.csv")]
    assert len(rows)==8*len(h.NAMES)
    for p in d.CASES:
        block=[v for v in rows if v["panel"]==p]
        print(p,block[0]["shape"],block[0]["narrow"],block[0]["fail"],min(float(t["shape"])for t in block))
    table(root/"base.csv",rows)
    archive(home,root,["base.csv"],"pack194_")


if __name__=="__main__":
    name,path,index=sys.argv[1:]
    if index=="summary":collect(Path(name),Path(path))
    else:run(Path(name),Path(path),int(index))
