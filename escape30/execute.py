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
from . import interface as V, plan as P, budget, curriculum

M, I, H = T.M, T.I, P.H


def create(mode,arm,data=None):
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
    average=not arm.startswith("Escape.Raw")
    return budget.fit(factory,loss,data,seed,device=device,average=average,**opts)


def train(home,code,slot,i,item,study,meta,augmented,mixsecs):
    mode,arm,seed=item
    assert arm in P.ADDED
    file=P.record(home,code,item)
    assert file==T.filename(T.root(home,code),*item)
    if file.exists():
        q=T.read_record(file,code,item,slot)
        assert q["source"]==meta and q["index"]==i and q["augmented"]==augmented
        print("verified",i,*item,flush=True)
        return
    # Baseline on the corresponding slot, with matched batch stream.
    src,k,old=next((j,k,t)for j in (1,3,5,7)
                   for k,t in enumerate(T.jobs(j)) if t[2]==seed)
    assert old[0]==mode
    old_record=T.read_record(P.record(home,code,old),H.TRAIN,old,src,verify=False)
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
           augmented=augmented,mixsecs=mixsecs,node=T.socket.gethostname(),device=torch.cuda.get_device_name(),
           start=t0,end=end,version=str(torch.__version__),cuda=str(torch.version.cuda),
           peak=torch.cuda.max_memory_allocated(),clock=c,weights=weights,checks=checks)
    T.P.publish(file,q)
    print("saved",i,*item,c["used"]["time"][0],round(c["used"]["fixed"][1],2),
          int(q["peak"]/1.e6),flush=True)


def previous(home,slot,limit=12*3600):
    # A removed or failed earlier worker may release its flock before
    # a retry is scheduled. Never occupy its predecessor lock while a
    # recovery chain is outstanding. No CUDA work in this window.
    end=time.monotonic()+limit
    while True:
        if all(completed(home,slot,k) for k in ("value",)):
            return
        if time.monotonic()>end:
            raise TimeoutError("predecessor needs recovery")
        time.sleep(5)


def completed(home,slot,stage):
    file=home/f"{stage}{slot}.log"
    if not file.exists():
        return False
    lines=file.read_text(errors="replace").splitlines()
    return bool(lines and lines[-1].startswith(f"finished {slot} 0 [] "))


def control(home,slot):
    f=home/f"value{slot}.log"
    lines=f.read_text(errors="replace").splitlines()
    if not lines or not lines[-1].startswith(f"finished {slot} 0 [] "):
        raise RuntimeError("Previous blind evaluation is incomplete")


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
    T.pinned(home,P.WEIGHTS)
    P.pin(home,code)
    torch.set_num_threads(1)
    print("queued",slot,code,time.time(),flush=True)
    folder=T.root(home,code)
    folder.mkdir(exist_ok=True,parents=True)
    mode=P.MODE
    tasks=P.training(slot)
    previous(home,slot)
    with (home/f"sixteenth{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        control(home,slot)
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        assert "A800" in torch.cuda.get_device_name()
        t=time.monotonic()
        print("start",slot,mode,len(tasks),time.time(),flush=True)
        study,meta=load(home,slot,mode)
        start_mix=time.monotonic()
        study=curriculum.mix(study,mode)
        torch.cuda.synchronize()
        mixsecs=time.monotonic()-start_mix
        augmented={k:I.tag(v.cpu().numpy())for k,v in zip(I.FAMILIES,study)}
        print('augmentation',slot,augmented,mixsecs,flush=True)
        print("ready",slot,mode,T.U.sensors(slot),time.time(),flush=True)
        stop=threading.Event()
        monitor=threading.Thread(target=T.telemetry,args=(folder/f"meter{slot}.csv",slot,stop),daemon=True)
        monitor.start()
        failed=[]
        try:
            for i,item in enumerate(tasks):
                try:
                    train(home,code,slot,i,item,study,meta,augmented,mixsecs)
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
