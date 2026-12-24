"""Frozen forecasts. Run inside the H27 extension with H26 on PYTHONPATH."""
from pathlib import Path
import gc
import json
import os
import sys
import time
import traceback
import torch
import numpy as np
from response26 import forecast as F
from . import plan as A

P,H,I,R,Q = A.P,A.H,A.I,A.R,A.Q
C,D,T = F.C,F.D,F.T


def data(home, public, device):
    mode = A.MODE
    x, y, signature = Q.E.cal(home, mode)
    a = A.matrix(home, public)
    assert x.shape == (3*Q.E.NTRAIN,75)
    z = torch.as_tensor(a, device=device)
    c = torch.as_tensor(x, device=device)
    target = C.core(torch.as_tensor(y,device=device))
    return ((z,C.diagnose(z,mode),I.tag(a)),
            (c,C.diagnose(c,mode),target,signature))


def predict(net, arm, test, cal, device):
    # Identical prediction and calibration operations as H26. Retain the
    # entire strip on all 2098 test rows and do not impose an H26 inverse
    # permutation or its 944-public-row cut on the new blinded stream.
    z,b,_ = test
    x,a,y,_ = cal
    warm = D.compare(net,x[:17],False)
    begin = F.stamp(device)
    if arm == P.NOMINEE:
        p,q,_,prior,_ = F.full(net,x)
    else:
        p,q,_ = D.batches(net,x,False)
    post = F.stamp(device)
    law = C.fit(a,C.core(p),q[:,:6],y)
    if arm == P.NOMINEE:
        extra = F.probability_raw(a,C.core(p),q,y,law,prior[:,:5])
    start = F.stamp(device)
    if arm == P.NOMINEE:
        p,q,base,chance,info = F.full(net,z)
    else:
        p,q,base = D.batches(net,z,arm in P.ADDED)
    finish = F.stamp(device)
    result = C.apply(b,C.core(p),q[:,:6],law)
    if arm == P.NOMINEE:
        result = torch.cat([result,F.probability_out(b,C.core(p),q,law,extra,chance)],1)
    stop = F.stamp(device)
    assert torch.isfinite(p).all() and torch.isfinite(q).all()
    fields = dict(deep=C.core(p).cpu().numpy(),factor=result[:,0].cpu().numpy(),
                  strip=p.cpu().numpy())
    if arm in P.ADDED:
        assert torch.isfinite(base).all() and base.shape == p.shape
        fields.update(logits=q.cpu().numpy(),base=C.core(base).cpu().numpy())
        fields.update(update=fields["deep"].astype(float)-fields["base"].astype(float))
    if arm == P.NOMINEE:
        fields.update(features=result.cpu().numpy(),law=info.cpu().numpy(),
                      baseline=base.cpu().numpy())
    for i in range(0,len(z),Q.PUBLIC):
        part = {k:v[i:i+Q.PUBLIC] for k,v in fields.items()}
        F.verify(part,arm,len(part["strip"]))
    metrics = dict(cal_pass=post-begin,cal_fit=start-post,predict=finish-start,
                   adjustment=stop-finish,warm=warm,rate=[s[-1].tolist() for s in law])
    return fields,metrics


def issue(home, code, slot, job, test, cal, device):
    source,index,item,budget = job
    m,arm,seed = item
    path = P.record(home,A.WEIGHTS,item)
    upstream = A.WEIGHTS if arm in P.ADDED else H.TRAIN
    q = T.read_record(path,upstream,item,source,verify=False)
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
    net = F.restore(checkpoint,m,arm,device)
    t1 = F.stamp(device)
    fields,stats = predict(net,arm,test,cal,device)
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
    here = Path(__file__).resolve().parents[1]
    assert here == home/("src"+code[:10]) and H.checksum(here/"pins.sha256") == code
    for line in (here/"pins.sha256").read_text().splitlines():
        h,k = line.split("  ")
        assert H.checksum(here/k) == h
    A.check()
    torch.set_num_threads(1)
    dest = A.outputs(home,code)
    dest.mkdir(parents=True,exist_ok=True)
    print("queued",slot,code,time.time(),flush=True)
    with (home/f"eleventh{slot}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs = list(A.jobs(slot))
        deadline = time.monotonic()+7200
        while any(not P.record(home,A.WEIGHTS,item).exists() for _,_,item,_ in jobs):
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
        for i,job in enumerate(jobs,1):
            try:
                issue(home,code,slot,job,test,cal,"cuda")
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
                D.N.run(home,A.MODE,arm,test[0].cpu().numpy(),dest,code)
            except Exception:
                traceback.print_exc()
                failed.append(arm)
        print("finished",slot,len(failed),failed,time.time(),flush=True)
        if failed:
            raise RuntimeError(failed)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
