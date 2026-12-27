"""H52 frozen H50 plus twelve paired capacity and mechanism checks."""
import os,sys,time
from pathlib import Path
import numpy as np
import torch
from interior50 import forward as H
from interior50.forward import (V,area,views,pad,simple,root,trace,R,N,C,CPU,SIMPLE,
                                ARCHIVE,ANALYTIC,D,path_for,residency,tick,M,J,
                                BASE,MAIN,PROPOSAL,EXTRA,learned)
from . import runner as U,controls as K

EXPERIMENT="8cf9ffbbc174bfa2c1e55d19e325f2bbb0ac43ef9908b58d98d45ef9a6ecf42f"
HELD=dict(Inclusion=3564,Interface=3600,Buoyant=5472,LayerDNS=3456)
COUNTS=dict(H.COUNTS,**HELD)
LEARNED=H.LEARNED+K.ALL
PLAIN=H.PLAIN+K.ALL
RIVALS=PLAIN+M.NAMES[1:-3]+M.REPLAYS
ALL=RIVALS+(PROPOSAL,)
assert len(ALL)==len(set(ALL))==54


def factory(p,k):
    return K.build(p,k)if k in K.ALL else H.factory(p,k)


def locate(home,k,p,slot):
    if k not in K.ALL:return H.locate(home,k,p,slot)
    receipt=R.read(root(home,BASE)/"shared"/(p+".json"))
    tag=p+"_"+k
    a=path_for(root(home,EXPERIMENT),tag,slot)
    return D.metadata(root(home,EXPERIMENT),slot,tag,EXPERIMENT,receipt["bank"]),a.with_suffix(".pt")


@torch.no_grad()
def profile(model,x):
    # Single physical forward for each query, without secondary replays.
    # All readers on identical 1024-record contiguous batches.
    z=x[:1024].contiguous()
    assert len(z)==1024
    for _ in range(8):model(z)
    times=[]
    for _ in range(5):
        start=tick()
        for _ in range(16):value=model(z)
        times.append((tick()-start)/16)
    assert torch.isfinite(value).all()
    return float(np.median(times))


def index(home,key):
    if key=="Archive":return dict(archive=key,inputs=ARCHIVE,rows=COUNTS[key])
    assert key in COUNTS
    d=R.read(home/(key+"Fields.json"))
    assert d["archive"]==key and d["rows"]==COUNTS[key]
    return dict(archive=key,inputs=R.digest(d["inputs"]),rows=d["rows"])


def read(home,key):
    d=index(home,key)
    a=C.load(home/(key+"Inputs.zip"),d["inputs"])
    assert set(a)=={"x"}
    x=a["x"]
    assert x.shape==(d["rows"],5,len(C.sites()))and x.dtype==np.float32 and np.isfinite(x).all()
    return x,d


def check(k,z,n):
    keys={"pred","confidence"}if k==PROPOSAL else {"pred"}
    assert set(z)==keys
    if k==PROPOSAL:assert z["confidence"].shape==(n,3,4)
    m=len(SIMPLE) if k==CPU else (1+len(EXTRA)if k==PROPOSAL else 1)
    assert z["pred"].shape==(m,n,3,16)
    assert all(t.dtype==np.float32 and np.isfinite(t).all()for t in z.values())


def recover(stem,k,n):
    a=R.read(stem.with_suffix(".json"))
    z=C.load(stem.with_suffix(".zip"),a["file"])
    check(k,z,n)
    return z,a


def save(stem,k,z,d):
    check(k,z,d["rows"])
    stem.parent.mkdir(exist_ok=True,parents=True)
    digest=C.pack(stem.with_suffix(".zip"),z)
    R.put(stem.with_suffix(".json"),R.encode(dict(d,file=digest)))


def cpu(home,code,keys):
    from threadpoolctl import threadpool_limits
    U.pinned(home,code)
    with threadpool_limits(1):
        for g in keys:
            x,d=read(home,g)
            for p in U.LAYOUTS:
                path=area(home,code,g,-1,p,CPU,"static")
                if path.with_suffix(".json").exists():
                    recover(path,CPU,len(x))
                    continue
                start=time.monotonic()
                z=simple(x,p)
                elapsed=time.monotonic()-start
                save(path,CPU,z,dict(d,code=code,layout=p,method=CPU,slot=-1,clock="static",seconds=elapsed))
                print("cpu",g,p,elapsed,flush=True)


def kernels(home,code,slot,keys,values):
    for i,(k,p)in enumerate((k,p)for k in N.TYPES for p in U.LAYOUTS):
        if i%8!=slot:continue
        data,m=U.bank(root(home,BASE),p)
        fits=[]
        times=[]
        for j in range(3):
            start=tick()
            f=N.fit(data,p,k,j)
            times.append(tick()-start)
            fits.append(f)
        for g in keys:
            x,d=values[g]
            path=area(home,code,g,slot,p,k,"static")
            if path.with_suffix(".json").exists():
                recover(path,k,len(x))
                continue
            a=[torch.as_tensor(v,device="cuda")for v in views(x,p)]
            start=tick()
            v=[]
            for j,f in enumerate(fits):
                z=torch.cat([f(pad(u,4096))[:len(u)]for u in a[j].split(4096)])
                v.append(z)
            out=dict(pred=torch.stack(v,1)[None].cpu().numpy())
            elapsed=tick()-start
            save(path,k,out,dict(d,code=code,layout=p,method=k,slot=slot,clock="static",
                    seconds=elapsed,fit=times,source=m["bank"]))
        print("kernel",k,p,times,flush=True)
        del fits,data,f


@torch.no_grad()
def gpu(home,code,slot,keys):
    import fcntl
    U.pinned(home,code)
    D.settings()
    assert slot in range(8)and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    print("pending",slot,code,time.time(),flush=True)
    with (home/f"ctrl52{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        done=R.read(root(home,EXPERIMENT)/f"complete{slot}.json")
        assert done["code"]==EXPERIMENT and done["slot"]==slot
        hardware=residency(slot%4)
        values={g:read(home,g)for g in keys}
        print("entered",slot,time.time(),flush=True)
        for p in U.LAYOUTS:
            xs={g:[torch.as_tensor(v,device="cuda")for v in views(x,p)]for g,(x,d)in values.items()}
            for k in LEARNED:
                a,path=locate(home,k,p,slot)
                assert a["gpu"][0]==hardware[0]
                weights=torch.load(path,map_location="cuda")
                start=tick()
                model=factory(p,k).to("cuda").eval()
                setup=tick()-start
                for clock in U.G.CLOCKS:
                    model.load_state_dict(weights[clock],strict=True)
                    latency=profile(model,xs[keys[0]][0])
                    for g in keys:
                        d=values[g][1]
                        target=area(home,code,g,slot,p,k,clock)
                        if target.with_suffix(".json").exists():
                            recover(target,k,d["rows"])
                            continue
                        start=tick()
                        z=learned(model,xs[g])
                        elapsed=tick()-start
                        save(target,k,z,dict(d,code=code,layout=p,method=k,slot=slot,
                            clock=clock,weights=a["weights"],seconds=elapsed,setup=setup,forward1024=latency))
                del model,weights
                print("predicted",slot,p,k,round(time.time(),2),flush=True)
        kernels(home,code,slot,keys,values)
        for g in keys:
            R.put(root(home,code)/g/str(slot)/"complete.json",
                  R.encode(dict(values[g][1],slot=slot,code=code,device=hardware[0])))
        print("finished",slot,time.time(),flush=True)


if __name__=="__main__":
    base=Path(sys.argv[1]).resolve()
    code=sys.argv[2]
    slot=int(sys.argv[3])
    keys=sys.argv[4:]
    assert keys and all(k in COUNTS for k in keys)
    if slot<0:cpu(base,code,keys)
    else:gpu(base,code,slot,keys)
