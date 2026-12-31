"""Measure the common fixed prior in native physical units, old episodes only."""
import sys,time,torch
from pathlib import Path
from . import proxy116 as p,opened80 as dev,controls85 as ctrl
from .registry import ar,save,table
from .design80 import ctr


def predict(net,h,q,g,block=128):
    rows=[]
    for x,y in zip(h.split(block),q.split(block)):
        h0=p.l.gather(x,g)[0][:,:,0]
        obs=torch.cat((h0,y),1)
        raw=p.old.h53(net,obs,g,0)
        rows.append(ctr(raw.double()))
    return torch.cat(rows)


def read(home,n,g,i):
    path=home/f"{n}_{g}_{i}.npz"
    meta=ar.get(path.with_suffix(".json"))
    assert meta["model"]==p.DIGEST[i] and meta["clock"]==p.CLOCK
    assert (meta["slot"],meta["gap"],meta["panel"])==(i,g,n)
    return torch.from_numpy(ar.load(path,meta["sha"])["pred"])


@torch.no_grad()
def test(root,home,i,total):
    torch.set_num_threads(1)
    assert total==8
    start=time.time()
    net=p.anchor(home,i,"cpu")
    rows=[]
    for n,d,g,h,q,y in dev.studies(home,device="cpu"):
        f=root/f"{n}_{g}_{i}.npz"
        if not f.with_suffix(".json").is_file():
            t=time.time()
            z=predict(net,h,q,g)
            assert z.shape==(len(h),q.shape[1]+20,16) and z.isfinite().all()
            sh=save(f,pred=z.numpy())
            ar.put(f.with_suffix(".json"),dict(panel=n,gap=g,slot=i,model=p.DIGEST[i],
                    clock=p.CLOCK,sha=sh,seconds=time.time()-t))
        z=read(root,n,g,i)
        t=p.l.gather(h,g)[1]
        raw=dev.ratios(z[:,20:,None],y,True)[0]
        proxy=dev.ratios(z[:,:20,None],t,True)[0]
        rows.append(dict(slot=i,panel=n,gap=g,n=len(h),t=len(q[0]),main=raw,proxy=proxy))
        print(n,g,i,len(h),len(q[0]),round(raw,5),round(proxy,5),round(time.time()-start),flush=True)
    assert len(rows)==24
    table(root/f"score{i}.csv",rows)
    for g in (14,4):
        print("mean",g,sum(r["main"]for r in rows if r["gap"]==g)/12)
    print("end",i,round(time.time()-start),flush=True)


if __name__=="__main__":
    job,path,i,n=sys.argv[1:]
    test(Path(job),Path(path),int(i),int(n))
