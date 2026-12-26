"""Per-layout readers and a label-free split of four archived test inputs."""
import os,sys,time,io,gc,traceback
from pathlib import Path
import numpy as np
import torch
from . import baseline as B,geometry as G,deploy as D,candidate as Q,transport as T
from . import cases as C,trace,classical as N
from design43 import records as R
from span41.deploy import path_for,residency,tick

BASE=Q.F.BASE
FINISH=Q.FINISH
MAIN="6a81c7de372ae1ba5acd20544b2585adc0bc8926c19f1975466bb33961fabd95"
COUNTS={"Archive":12288,"Room":6144,"Plate":7776,"Solar":2250}
ARCHIVE="b1d975009afe7686d25dfef7cc784beaed584b9abd2c4917f88fc10b15455321"
SIMPLE=("Hold","IDW","Mean","Near","Plane","Trace","TraceJ0")
LEARNED=G.BASIC+T.NAMES
CPU="Simple"
PROPOSAL=T.PRIMARY
ANALYTIC=T.EXTRA[:3]
VARIANTS=T.EXTRA[3:]
PLAIN=G.BASIC+SIMPLE+N.TYPES+ANALYTIC
RIVALS=PLAIN+T.NAMES[1:]+VARIANTS
ALL=RIVALS+(PROPOSAL,)
assert len(ALL)==len(set(ALL))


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


def root(home,code):return home/("job"+code[:10])


def locate(home,k,p,slot):
    tag=p+"_"+k
    if k in G.BASIC:
        a=path_for(root(home,BASE),tag,slot)
        b=path_for(root(home,FINISH),tag,slot)
        assert a.with_suffix(".json").exists()!=b.with_suffix(".json").exists()
        code=BASE if a.with_suffix(".json").exists()else FINISH
    else:code=MAIN
    shared=root(home,BASE)/"shared"
    receipt=R.read(shared/(p+".json"))
    doc=D.metadata(root(home,code),slot,tag,code,receipt["bank"])
    return doc,path_for(root(home,code),tag,slot).with_suffix(".pt")


def area(home,code,key,slot,layout,name,clock):
    return root(home,code)/key/str(slot)/layout/(name+"_"+clock)


def check(k,z,n):
    keys={"pred","confidence"}if k==PROPOSAL else {"pred"}
    assert set(z)==keys
    if k==PROPOSAL:assert z["confidence"].shape==(n,3,4)
    m=len(SIMPLE) if k==CPU else (1+len(T.EXTRA)if k==PROPOSAL else 1)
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


def pad(x,batch):
    n=len(x)
    if n==batch:return x
    assert 0<n<batch
    return torch.cat((x,x.new_zeros(batch-n,75)))


def views(x,p):
    return [C.axes(x,p,j)for j in range(3)]


def learned(net,all_x):
    ys=[]
    extra=[]
    batch=256
    for j,x in enumerate(all_x):
        v=[]
        h=[]
        for z0 in x.split(batch):
            z=pad(z0,batch)
            if net.kind==PROPOSAL:
                net.mode="Main"
                value,scale,q,r,b,s=net.dispatch(z)
                u=[value[:,j]*scale[:,0]]
                h.append(torch.stack((q[:,j],r[:,j],b[:,j],s[:,j]),1)[:len(z0)])
                for mode in T.EXTRA:
                    net.mode=mode
                    u.append(net(z)[:,j])
                net.mode="Main"
                v.append(torch.stack(u,0)[:,:len(z0)])
            else:v.append(net(z)[None,:len(z0),j])
        ys.append(torch.cat(v,1))
        if h:extra.append(torch.cat(h))
    out=dict(pred=torch.stack(ys,2).cpu().numpy())
    if extra:out["confidence"]=torch.stack(extra,1).cpu().numpy()
    return out


def simple(x,p):
    loc=np.asarray(G.points(p))
    c=np.asarray(G.CORE)
    r2=((c[:,None]-loc[None])**2).sum(2)
    f=np.column_stack([np.ones(25),loc-9.5])
    plane=np.column_stack([np.ones(16),c-9.5])@np.linalg.pinv(f)
    def go(v,j):
        d=v[:,50:].astype(float)-v[:,25:50].astype(float)
        z=v-v.mean(1,keepdims=True)
        unit=(z*z).mean(1,keepdims=True).clip(1.e-16)**.5
        z=z/unit
        out=[np.zeros((len(v),16))]
        for w in (1./r2,np.ones_like(r2),r2==r2.min(1,keepdims=True),plane):
            out.append(d@(w/w.sum(1,keepdims=True)).T)
        for stable in (False,True):
            y=np.concatenate([trace.predict(z[i:i+144],p,stable,j).astype("f")
                                  for i in range(0,len(v),144)])*unit
            out.append(y)
        return np.stack(out)
    return dict(pred=np.stack([go(v,j)for j,v in enumerate(views(x,p))],2).astype("f"))


def cpu(home,code,keys):
    from threadpoolctl import threadpool_limits
    D.pinned(code)
    with threadpool_limits(1):
        for g in keys:
            x,d=read(home,g)
            for p in G.LAYOUTS:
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
    for i,(k,p)in enumerate((k,p)for k in N.TYPES for p in G.LAYOUTS):
        if i%8!=slot:continue
        data,m=D.shared(root(home,BASE),p)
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
    D.pinned(code)
    D.settings()
    assert slot in range(8)and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    print("queued",slot,code,time.time(),flush=True)
    with (home/f"witness46{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        done=R.read(root(home,MAIN)/f"complete{slot}.json")
        assert done["code"]==MAIN and done["slot"]==slot
        hardware=residency(slot%4)
        values={g:read(home,g)for g in keys}
        print("entered",slot,time.time(),flush=True)
        for p in G.LAYOUTS:
            xs={g:[torch.as_tensor(v,device="cuda")for v in views(x,p)]for g,(x,d)in values.items()}
            for k in LEARNED:
                a,path=locate(home,k,p,slot)
                assert a["gpu"][0]==hardware[0]
                weights=torch.load(path,map_location="cuda")
                start=tick()
                model=(B.Reader if k in G.BASIC else T.Reader)(p,k).to("cuda").eval()
                setup=tick()-start
                for clock in G.CLOCKS:
                    model.load_state_dict(weights[clock],strict=True)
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
                            clock=clock,weights=a["weights"],seconds=elapsed,setup=setup))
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
