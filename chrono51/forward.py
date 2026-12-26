"""H51 inference. The clocks and calibration source agree for all adapted readers."""
import os,sys,time
from pathlib import Path
import numpy as np
import torch
from interval46 import forward as V
from interval46.forward import area,views,pad,simple,root,trace,R,N,C,CPU,SIMPLE,ARCHIVE,ANALYTIC,D
from span41.deploy import path_for,residency,tick
from aperture47 import stage as J
from . import runner as U,order as M

BASE=M.BASE
MAIN="96a04207697a4319a11bfae70997ad5a797d84f2231e270a820848463c5a415a"
COUNTS=dict(V.COUNTS,Single=2376,Diffuse=2376,Stages=1920,Pressure=4096,Porous=4608)
LEARNED=U.REFS+M.REFIT+M.NAMES
PROPOSAL=M.PRIMARY
EXTRA=M.REPLAYS+ANALYTIC
PLAIN=U.REFS+M.REFIT+SIMPLE+N.TYPES+ANALYTIC
RIVALS=PLAIN+M.NAMES[1:]+M.REPLAYS
ALL=RIVALS+(PROPOSAL,)
assert len(ALL)==len(set(ALL))
def factory(p,k):
    return U.build(p,k)if k in U.REFS else M.factory(p,k)


def locate(home,k,p,slot):
    code=BASE if k in U.REFS else MAIN
    receipt=R.read(root(home,BASE)/"shared"/(p+".json"))
    tag=p+"_"+k
    a=path_for(root(home,code),tag,slot)
    return D.metadata(root(home,code),slot,tag,code,receipt["bank"]),a.with_suffix(".pt")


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
    if k==PROPOSAL:assert z["confidence"].shape==(n,3,7)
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


def learned(net,all_x):
    ys=[]
    extra=[]
    batch=256
    if net.kind==PROPOSAL:helper=V.T.Library("Cross").to(next(net.parameters()).device)
    for j,x in enumerate(all_x):
        v=[]
        h=[]
        for z0 in x.split(batch):
            z=pad(z0,batch)
            if net.kind==PROPOSAL:
                net.mode="Main"
                value,scale,q,r,b,align,logits,gate=net.dispatch(z)
                posterior=logits.softmax(1)
                correct=(posterior.argmax(1)==1).to(value.dtype)
                correct=torch.where(logits.amax(1)==logits.amin(1),correct*0.+1./3.,correct)
                u=[value[:,j]*scale[:,0]]
                h.append(torch.stack((q[:,j],r[:,j],b[:,j],align[:,j],posterior[:,1],gate[:,0],correct),1)[:len(z0)])
                for mode in M.REPLAYS:
                    net.mode=mode
                    u.append(net(z)[:,j])
                net.mode="Main"
                batch_norm,_=V.B.normalize(z)
                _,_,post,raw,safe,*_=helper.evaluate(batch_norm)
                u.extend(t[:,j]*scale[:,0]for t in (raw,post,safe))
                tolerance=3.e-5*(scale[:,0].abs()+u[1].abs()+u[2].abs())+1.e-20
                assert ((u[0]-u[1]-u[2]).abs()<tolerance).all()
                v.append(torch.stack(u,0)[:,:len(z0)])
            else:v.append(net(z)[None,:len(z0),j])
        ys.append(torch.cat(v,1))
        if h:extra.append(torch.cat(h))
    out=dict(pred=torch.stack(ys,2).cpu().numpy())
    if extra:out["confidence"]=torch.stack(extra,1).cpu().numpy()
    return out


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
    with (home/f"order51{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        done=R.read(root(home,MAIN)/f"complete{slot}.json")
        assert done["code"]==MAIN and done["slot"]==slot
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
