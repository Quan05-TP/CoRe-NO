"""Single-process A800 worker for the supplemental trial.

Train with exactly the same study loader, optimizer, exposure and time rules.
When started by the production launcher, a per-card flock is held until
the previous stage exits. No NCCL, competing processes or cross-slot waits.
"""
from pathlib import Path
import traceback, gc, json, os, time, sys, threading
import torch
import numpy as np
from continuum25 import trial as T
from . import observer as V, plan as P

M, I, H = T.M, T.I, P.H


def create(mode,arm,data=None):
    if arm in T.NAMES:
        return T.create(mode,arm,data)
    if arm not in P.ADDED:
        raise ValueError(arm)
    return V.build(mode,arm,data)


def fit(mode,arm,seed,data,device="cuda",**opts):
    objective=None
    def factory():
        nonlocal objective
        m,objective=create(mode,arm,data)
        return m
    def loss(p,y,q,net):
        return objective(p,y,q,net)
    return M.fit(factory,loss,data,seed,device=device,**opts)


def train(home,code,slot,i,item,study,meta):
    mode,arm,seed=item
    assert arm in P.ADDED
    file=P.record(home,code,item)
    assert file==T.filename(T.root(home,code),*item)
    if file.exists():
        q=T.read_record(file,code,item,slot)
        assert q["source"]==meta and q["index"]==i
        print("verified",i,*item,flush=True)
        return
    # Baseline on the corresponding slot, with matched batch stream.
    k,old=next((j,t)for j,t in enumerate(T.jobs(slot)) if t[2]==seed)
    old_record=T.read_record(P.record(home,code,old),H.TRAIN,old,slot,verify=False)
    assert old_record["index"]==k and old_record["source"]==meta
    print("begin",i,*item,time.time(),flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0=time.time()
    m,c,states=fit(mode,arm,seed,study,fixed=T.FIXED,maximum=T.MAXIMUM,
                   batch=T.BATCH,limit=T.LIMIT,quantum=M.QUANTUM)
    end=time.time()
    assert c["draw"]==old_record["clock"]["draw"]
    weights={b:M.save(T.statefile(file,b),states[b]) for b in T.BUDGETS}
    checks={}
    for b in T.BUDGETS:
        m.load_state_dict(states[b],strict=True)
        checks[b]=T.sanity(m,study)
    q=dict(code=code,mode=mode,arm=arm,seed=seed,source=meta,slot=slot,index=i,
           node=T.socket.gethostname(),device=torch.cuda.get_device_name(),
           start=t0,end=end,version=str(torch.__version__),cuda=str(torch.version.cuda),
           peak=torch.cuda.max_memory_allocated(),clock=c,weights=weights,checks=checks)
    T.P.publish(file,q)
    print("saved",i,*item,c["used"]["time"][0],round(c["used"]["fixed"][1],2),
          int(q["peak"]/1.e6),flush=True)


def control(home,slot):
    log=home/f"predict{slot}.log"
    tail=log.read_text(errors="replace").splitlines()
    if not tail or not tail[-1].startswith(f"finished {slot} 0 [] "):
        raise RuntimeError("H25 prediction incomplete on this card")
    assert all(P.record(home,H.TRAIN,q).is_file() for q in T.jobs(slot))
    assert (home/f"trial{slot}.log").read_text(errors="replace").splitlines()[-1].startswith(
           f"finished {slot} 88 []")


def load(home,slot,mode):
    data=[]
    meta={}
    for k in I.FAMILIES:
        z,h=T.L.draw(home,"study",k,mode,"cuda",verify=True)
        data.append(z)
        meta[k]=[list(z.shape),h]
        print("loaded",slot,k,len(z),flush=True)
    meta["positions"]=I.tag(I.arrays()[mode])
    torch.cuda.synchronize()
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(8,device="cuda"))],lr=M.LR)
    return data,meta


def main(home,code,slot):
    import fcntl
    P.check()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    assert P.jobs(slot,T.NAMES)==T.jobs(slot)
    T.pinned(home,code)
    torch.set_num_threads(1)
    print("queued",slot,code,time.time(),flush=True)
    folder=P.fit_root(home,code)
    folder.mkdir(exist_ok=True,parents=True)
    mode=P.MODES[slot%2]
    tasks=P.jobs(slot)
    with (home/f"eighth{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        control(home,slot)
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        assert "A800" in torch.cuda.get_device_name()
        t=time.monotonic()
        print("start",slot,mode,len(tasks),time.time(),flush=True)
        study,meta=load(home,slot,mode)
        print("ready",slot,mode,T.U.sensors(slot),time.time(),flush=True)
        stop=threading.Event()
        monitor=threading.Thread(target=T.telemetry,args=(folder/f"meter{slot}.csv",slot,stop),daemon=True)
        monitor.start()
        failed=[]
        try:
            for i,item in enumerate(tasks):
                try:
                    train(home,code,slot,i,item,study,meta)
                except Exception:
                    traceback.print_exc()
                    print("fault",i,*item,flush=True)
                    failed.append(i)
                    if not torch.isfinite(study[0][0]).all():
                        raise
                gc.collect()
                print("progress",slot,i+1,len(tasks),len(failed),int(time.monotonic()-t),flush=True)
        finally:
            stop.set()
            monitor.join(timeout=9.)
    print("finished",slot,len(tasks),failed,time.time(),flush=True)
    if failed:
        raise RuntimeError(failed)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
