"""H255. Development only. Never read the final synthetic or reserve panels."""
from . import model251 as n,features254 as f
from .registry import ar,table,save
from .report69 import archive
from pathlib import Path
import numpy as np,torch,sys,time
STAGE="pilot255a"
STEPS=2816
EXTRA=("Evidence","Modes")


def check(home):
    return all(f.file(home/f.STAGE,f"Dev{i}_25",i).with_suffix(".json").exists()for i in range(8))


def test(root,i,key,net,dev,src,mode):
    cand,radius,p=n.infer(net,src,key,mode)
    y=dev["y"]
    raw=cand.double()*dev["scale"][:,None]
    norm=lambda z:z.norm(dim=-1)
    err=norm(y-raw)
    rr=radius.double()*dev["scale"]
    rows=[]
    for group in range(8):
        sl=dev["group"]==group
        df=err[sl]
        ratio=norm(y[sl]).sum()
        rows.append(dict(slot=i,method=key,mode=mode,group=f.a.data.GROUPS[group],e=float(df.sum()/ratio),
            amp=float(norm(raw[sl]).sum()/ratio),radius=float(rr[sl].sum()/ratio),
            zero=float((p[sl,-1].mean(1)).mean()),linear=float(p[sl,:20].sum(1).mean()),
            delay=float(p[sl,-23:].sum(1).mean())))
    print(key,mode,"%.6g"%np.mean([v["e"]for v in rows]),*["%.4g"%v["e"] for v in rows],flush=True)
    return rows


def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    f.a.d.b.timecheck()
    for j in range(900):
        if check(home):break
        time.sleep(3.)
    assert check(home)
    key=(n.METHODS+EXTRA)[i]
    seed=255371+(i//6)*63671
    data=n.frames(home,range(24))
    norm=n.normalize(data)
    dims=n.dimensions(data)
    src=n.convert(data,norm,True)
    dev=n.frames(home,range(24,26))
    dst=n.convert(dev,norm)
    print("ready",key,len(data["x"]),len(dev["x"]),dims,flush=True)
    warmup,_=n.train(key,src,dims,963,48)
    fit,meta=n.train(key,src,dims,seed,STEPS)
    print("trained",key,meta,flush=True)
    rows=[]
    modes=("base","collapsed","no_gain","no_risk","no_median")if key=="Evidence"else("base",)
    for mode in modes:rows.extend(test(root,i,key,fit,dev,dst,mode))
    table(root/f"scores{i}.csv",rows)
    ar.put(root/f"checks{i}.json",dict(slot=i,key=key,seed=seed,**meta))
    print("end",i,flush=True)


def seal(root,home):
    scores=[v for i in range(8)for v in f.a.rep.read(root/f"scores{i}.csv")]
    checks=[ar.get(root/f"checks{i}.json")for i in range(8)]
    for i in range(8):
        for mode in ("base","collapsed","no_gain","no_risk","no_median"):
            items=[r for r in scores if int(r["slot"])==i and r["mode"]==mode]
            if items:print(i,items[0]["method"],mode,np.mean([float(v["e"])for v in items]))
    table(root/"scores.csv",scores)
    table(root/"checks.csv",checks)
    archive(home,root,["scores.csv","checks.csv"],"pack255_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
