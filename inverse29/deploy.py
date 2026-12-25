"""Frozen forecasts. Run inside the H29 extension with H26 on PYTHONPATH."""
from pathlib import Path
import gc
import json
import os
import sys
import time
import traceback
from . import stage as S
import torch
import numpy as np
from response26 import forecast as F
from transport28 import events, deploy as prior, blocks
from . import plan as A, interface as closure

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
    net,_=closure.build(mode,A.ALIASES.get(arm,arm),None)
    if arm in A.ALIASES:
        name=arm.split(".")[-1]
        net.rule.style=name
    net.load_state_dict(D.state(f),strict=True)
    net.to(device).eval()
    assert np.array_equal(net.core.cpu().numpy(),I.CORE)
    return net


def batches(net,arm,x):
    if arm not in A.COMPARATORS:
        return prior.batches(net,arm,x)
    rows=[net.propose(t) for t in x.split(D.QUANTUM)]
    p,q,v=(torch.cat(a) for a in zip(*rows))
    return p/40.,q[:,:6],v


def resources(net,test,cal,device):
    a=F.stamp(device)
    x,y,n=S.source(A.MODE,cal,device)
    sig=I.tag(torch.cat([x,y],1).cpu().numpy())
    bank=S.build(A.MODE,device)
    features=C.diagnose(x[n:],A.MODE)
    make=F.stamp(device)
    context=S.static_context(net.rule,x,bank)
    done=F.stamp(device)
    probes=S.static_context(net.rule,test[0],bank)
    stop=F.stamp(device)
    times=dict(shared_setup=make-a,shared_cal=done-make,shared_query=stop-done,
               simulated=sig,decision=n,validation=len(x)-n)
    return dict(source=(x,features,y,n),context=context,probes=probes,bank=bank,
                fit=[getattr(net.rule,"fit"+str(j)).clone()for j in range(5)],times=times)


def advanced(net,arm,test,aux,device):
    z,b,_=test
    x,a,y,n=aux["source"]
    for j,t in enumerate(aux["fit"]):
        if not torch.equal(t,getattr(net.rule,"fit"+str(j))):
            raise ValueError("mismatched source moments")
    warm=D.compare(net,x[:17],False)
    begin=F.stamp(device)
    prior=S.prepare(net,x,*aux["context"])
    moment=S.moments(net,x,y,n,prior)
    h=slice(n,None)
    p,q,extra=S.resolve(net,x[h],S.subset(prior,h),moment)
    post=F.stamp(device)
    law=C.fit(a,C.core(p),q,y[h])
    rawlaw=S.learn_events(x[h],C.core(p),q,y[h],extra,prior[-1][h])
    start=F.stamp(device)
    pred=S.prepare(net,z,*aux["probes"])
    p,q,notes=S.resolve(net,z,pred,moment)
    finish=F.stamp(device)
    result=C.apply(b,C.core(p),q,law)
    prob,shade,support,freq=S.chance(rawlaw,z,C.core(p),q,notes,pred[-1])
    stop=F.stamp(device)
    iso=S.isolator(net,z,moment,(p,q),aux["bank"])
    meta=dict(**aux["times"],isolation=iso)
    fields,metrics=record(p,q,notes,result,prob,shade,support,freq,
                          arm,begin,post,start,finish,stop,warm,law,meta)
    if arm==A.PRIMARY:
        # Retain exterior-only diagnostics and the separate proposed
        # center directions for evaluating conditional failure.
        parts=aux["probes"][1]
        fields.update(testimony=torch.cat([pred[-1],parts[0],parts[2],parts[8],
                                           parts[5],parts[10],pred[2]],1).cpu().numpy())
    return fields,metrics


def predict(net,arm,test,cal,device,aux=None):
    if arm in A.COMPARATORS:
        return advanced(net,arm,test,aux,device)
    z,b,_=test
    x,a,y,_=cal
    warm=D.compare(net,x[:17],False)
    begin=F.stamp(device)
    p,q,extra=batches(net,arm,x)
    post=F.stamp(device)
    law=C.fit(a,C.core(p),q,y)
    rawlaw=events.fit(x,C.core(p),q,y,A.MODE,extra)
    start=F.stamp(device)
    p,q,notes=batches(net,arm,z)
    finish=F.stamp(device)
    result=C.apply(b,C.core(p),q,law)
    prob,shade,support,freq=events.tell(rawlaw,z,C.core(p),q,A.MODE,notes)
    stop=F.stamp(device)
    return record(p,q,notes,result,prob,shade,support,freq,
                  arm,begin,post,start,finish,stop,warm,law,{})


def record(p,q,notes,result,prob,shade,support,freq,arm,begin,post,start,finish,stop,warm,law,meta):
    assert torch.isfinite(p).all() and torch.isfinite(q).all()
    fields=dict(deep=C.core(p).cpu().numpy(),factor=result[:,0].cpu().numpy(),
                trust=result[:,2].cpu().numpy(),score=q[:,0].cpu().numpy(),
                confidence=result[:,3:8].cpu().numpy(),chance=prob.cpu().numpy(),
                shade=shade.cpu().numpy(),support=support.cpu().numpy())
    if arm in A.DETAIL:
        assert notes.shape==(len(p),80) and torch.isfinite(notes).all()
        fields.update(detail=notes.cpu().numpy())
    if arm in A.STRIP:
        fields.update(strip=p.cpu().numpy())
    metrics=dict(cal_pass=post-begin,cal_fit=start-post,predict=finish-start,
                 adjustment=stop-finish,warm=warm,raw_rate=freq.tolist(),rate=[s[-1].tolist()for s in law])
    return fields,dict(**metrics,**meta)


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
    if arm in A.COMPARATORS:
        if not cache:
            cache.update(resources(net,test,cal,device))
            print("shared",slot,cache["times"],flush=True)
        aux=cache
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
    with (home/f"fifteenth{slot}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs = list(A.jobs(slot))
        deadline = time.monotonic()+12*3600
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
