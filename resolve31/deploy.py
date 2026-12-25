"""Frozen forecasts. Run inside the H31 extension with H26 on PYTHONPATH."""
from pathlib import Path
import gc
import json
import os
import sys
import time
import traceback
from . import staging as S, sources
import torch
import numpy as np
from response26 import forecast as F
from transport28 import blocks
from escape30 import deploy as prior
from . import plan as A, learn

P,H,I,R,Q = A.P,A.H,A.I,A.R,A.Q
C,D,T = F.C,F.D,F.T


def data(home, public, device):
    mode = A.MODE
    x, y, signature = Q.E.cal(home, mode)
    a = A.transform(A.matrix(home,public))
    assert x.shape == (3*Q.E.NTRAIN,75)
    z = torch.as_tensor(a, device=device)
    c = torch.as_tensor(x, device=device)
    target = C.core(torch.as_tensor(y,device=device))
    return ((z,C.diagnose(z,mode),I.tag(a)),
            (c,C.diagnose(c,mode),target,signature))


def restore(f,mode,arm,device):
    if arm not in A.COMPARATORS:
        return prior.restore(f,mode,arm,device)
    net,_=learn.model(A.ALIASES.get(arm,arm).split(".")[-1])
    net.load_state_dict(D.state(f),strict=True)
    net.to(device).eval()
    assert np.array_equal(net.core.cpu().numpy(),I.CORE)
    return net


def resources(net,test,cal,device):
    a=F.stamp(device)
    mem,x,y,n=sources.source(A.MODE,cal,device)
    sig=I.tag(torch.cat([torch.cat(mem,1),torch.cat([x,y],1)]).cpu().numpy())
    bank=S.resources(A.MODE,mem,device)
    features=C.diagnose(x[n:],A.MODE)
    make=F.stamp(device)
    context=S.context(x,bank)
    done=F.stamp(device)
    probes=S.context(test[0],bank)
    stop=F.stamp(device)
    times=dict(shared_setup=make-a,shared_cal=done-make,shared_query=stop-done,
               simulated=sig,decision=n,validation=len(x)-n)
    return dict(source=(x,features,y,n),context=context,probes=probes,bank=bank,times=times)


def predict(net,arm,test,cal,device,aux=None):
    if arm not in A.COMPARATORS:
        fields,stats=prior.predict(net,arm,test,cal,device,aux)
        # Previous pilot's supplemental diagnostics are superfluous.
        for label in ("testimony","z","w","frame","step"):
            fields.pop(label,None)
        return fields,stats
    z,b,_=test
    x,a,y,n=aux["source"]
    style=arm.split(".")[-1] if arm in A.ALIASES else S.U.MODE
    attested=arm==A.PRIMARY
    warm=D.compare(net,x[:17],False)
    begin=F.stamp(device)
    moment,p,q,extra=S.fit(net,x,y,n,aux["context"],style)
    post=F.stamp(device)
    law=C.fit(a,C.core(p),q,y[n:])
    rawlaw=S.calibrate(x[n:],C.core(p),q,y[n:],extra,aux["context"][0][n:])
    start=F.stamp(device)
    p,q,notes,other=S.resolve(net,z,aux["probes"],moment,style,attested)
    finish=F.stamp(device)
    result=C.apply(b,C.core(p),q,law)
    prob,shade,support,freq=S.chance(rawlaw,z,C.core(p),q,notes,aux["probes"][0])
    stop=F.stamp(device)
    iso=S.isolator(net,z,moment,(p,q),aux["bank"],style)
    meta=dict(**aux["times"],isolation=iso)
    fields,metrics=prior.prior.record(p,q,notes,result,prob,shade,support,freq,
                       A.Z.Z.PRIMARY,begin,post,start,finish,stop,warm,law,meta)
    if attested:
        fields["testimony"]=S.receipt(z,aux["probes"]).cpu().numpy()
        assert len(other)==4
        fields["book"]=moment[1].cpu().numpy()
        for k,t in zip(("z","w","frame","step"),other):
            fields[k]=t.cpu().numpy()
    return fields,metrics


def issue(home, code, slot, job, test, cal, device, cache):
    source,index,item,budget = job
    m,arm,seed = item
    path = A.record(home,code,item)
    upstream = A.upstream(code,arm)
    q = T.read_record(path,upstream,A.parent(item),source,verify=False)
    assert q["index"] == index and m == A.MODE
    dest = A.outputs(home,code)
    name = R.key(*item,budget)
    f = dest/(name+".npz")
    log = dest/(name+".json")
    meta = dict(code=code,slot=source,worker=slot,index=index,train=H.checksum(path),
                budget=budget,arm=arm,mode=m,seed=seed,input=test[-1],cal=cal[-1],
                weights=q["weights"][budget])
    if log.exists():
        loaded = json.loads(log.read_bytes())
        assert loaded["data"] == H.checksum(f) and all(loaded[k]==v for k,v in meta.items())
        return
    checkpoint = T.statefile(path,budget)
    assert H.checksum(checkpoint) == meta["weights"]
    t = F.stamp(device)
    net = restore(checkpoint,m,arm,device)
    t1 = F.stamp(device)
    aux=None
    if arm in A.COMPARATORS or arm in A.Z.COMPARATORS or arm in A.Z.Z.COMPARATORS:
        era=arm.split(".")[0]
        if era not in cache:
            cache.clear()
            setup=resources if arm in A.COMPARATORS else (
                   prior.resources if arm in A.Z.COMPARATORS else prior.prior.resources)
            cache[era]=setup(net,test,cal,device)
            print("shared",era,slot,cache[era]["times"],flush=True)
        aux=cache[era]
    fields,stats = predict(net,arm,test,cal,device,aux)
    if f.exists():
        with np.load(f,allow_pickle=False) as z:
            assert set(z.files)==set(fields) and all(np.array_equal(z[k],v) for k,v in fields.items())
    else:
        H.dump(f,**fields)
    digest = H.receipt(log,dict(**meta,**stats,load=t1-t,data=H.checksum(f)))
    print("exported",name,digest[:12],round(time.perf_counter()-t,3),flush=True)


@torch.no_grad()
def main(home,code,slot,public):
    import fcntl
    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(slot%4)
    T.pinned(home,A.WEIGHTS)
    A.pin(home,code)
    A.check()
    torch.set_num_threads(1)
    dest = A.outputs(home,code)
    dest.mkdir(parents=True,exist_ok=True)
    print("queued",slot,code,time.time(),flush=True)
    with (home/f"nineteenth{slot}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs = list(A.jobs(slot))
        deadline = time.monotonic()+16*3600
        while any(not A.record(home,code,item).exists() for _,_,item,_ in jobs):
            if time.monotonic() > deadline:
                raise TimeoutError("missing paired checkpoint")
            time.sleep(5)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert "A800" in torch.cuda.get_device_name()
        print("ready",slot,A.MODE,time.time(),flush=True)
        test,cal = data(home,public,"cuda")
        print("loaded",slot,test[-1],cal[-1],flush=True)
        failed = []
        cache = {}
        for i,job in enumerate(jobs,1):
            try:
                issue(home,code,slot,job,test,cal,"cuda",cache)
            except Exception:
                traceback.print_exc()
                failed.append(i)
                print("fault",slot,job,flush=True)
            if i%16 == 0:
                gc.collect()
                print("progress",slot,i,len(failed),time.time(),flush=True)
        if slot < len(R.NUMERIC):
            arm = R.NUMERIC[slot]
            try:
                if arm=="Nystrom":
                    blocks.install(D.N)
                D.N.run(home,A.MODE,arm,test[0].cpu().numpy(),dest,code)
            except Exception:
                traceback.print_exc()
                failed.append(arm)
        print("finished",slot,len(failed),failed,time.time(),flush=True)
        if failed:
            raise RuntimeError(failed)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
