"""Fit independently on eight reserved slots, then evaluate sealed observations."""
import os,sys,time,gc,traceback,json,threading
from pathlib import Path
import torch
import numpy as np
from span41.deploy import pinned,residency,path_for,write_state,tick
from . import protocol as A,forward as F,bounded
from design43 import records as R
from design43 import screen as S,clock as C



def ready(home,slot,timeout=18*3600):
    import fcntl
    path=home/f"alias{slot}.log"
    done=home/("job"+A.PRIOR[:10])/"out"/str(slot)/"complete.json"
    start=time.monotonic()
    while True:
        if time.monotonic()-start>timeout:raise TimeoutError("H44 predictions")
        if path.is_file() and done.is_file():
            lines=path.read_text(errors="replace").splitlines()
            if lines and lines[-1].startswith(f"finished {slot} "):break
        time.sleep(5)
    lock=(home/f"ensemble44{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert path.read_text(errors="replace").splitlines()[-1].startswith(f"finished {slot} ")
    evidence=R.read(done)
    assert evidence["code"]==A.PRIOR and evidence["slot"]==slot
    return lock


def settings():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def previous(root):
    return root.parent/("job"+A.SOURCE[:10])


def shared(root,slot,code):
    settings()
    # Read the exact H43 tensor. Never regenerate an approximation.
    src=previous(root)/"shared"
    start=tick()
    path=src/"bank.npy"
    seal=src/"bank.json"
    created=False
    hdr=R.read(seal)
    digest=R.digest(hdr["bank"])
    assert R.checksum(path)==digest and hdr["code"]==A.SOURCE
    a=np.load(path,allow_pickle=False)
    assert a.shape==(A.SOURCES,371) and a.dtype==np.float32 and np.isfinite(a).all()
    bank=torch.as_tensor(a,device="cuda")
    torch.optim.AdamW([torch.nn.Parameter(torch.ones(8,device="cuda"))])
    print("common",slot,digest,round(tick()-start,3),created,flush=True)
    doc=root/f"gpu{slot}.json"
    gpu=residency(slot%4)
    if doc.exists():
        info=R.read(doc)
        assert (info["source"],info["code"],info["gpu"][0])==(digest,code,gpu[0])
    else:
        R.put(doc,R.encode(dict(slot=slot,code=code,source=digest,gpu=gpu,
             seconds=tick()-start,created=created,torch=str(torch.__version__),cuda=torch.version.cuda)))
    return bank,digest


def metadata(root,slot,key,code,digest):
    path=path_for(root,key,slot)
    info=R.read(path.with_suffix(".json"))
    assert info["code"]==code and info["source"]==digest
    assert info["slot"]==slot and info["model"]==key and info["clock"]["seed"]==A.SEEDS[slot]
    assert R.checksum(path.with_suffix(".pt"))==info["weights"]
    return info


@torch.no_grad()
def verify(net,states,bank):
    checks=[]
    for clock in A.CLOCKS:
        net.load_state_dict(states[clock],strict=True)
        net.eval()
        x=bank[::3960,:355].contiguous()
        y=S.predict(net,x)[0]
        y2=S.predict(net,x.flip(0))[0].flip(0)
        assert torch.isfinite(y).all()and torch.isfinite(y2).all()
        error=((y-y2).abs()/(1.+y.abs())).max()
        checks.append([clock,float(y.abs().max()),float(error)])
    return checks


def train(root,slot,key,code,bank,digest):
    stem=path_for(root,key,slot)
    stem.parent.mkdir(exist_ok=True)
    if stem.with_suffix(".json").is_file():
        return metadata(root,slot,key,code,digest)
    settings()
    torch.cuda.reset_peak_memory_stats()
    print("begin",key,time.time(),flush=True)
    t0=time.time()
    start=tick()
    net,stats,states=C.fit(lambda:F.create(key,bank),bank,A.SEEDS[slot],**A.BUDGET)
    seconds=tick()-start
    assert stats["used"]["time"][1]<=A.BUDGET["limit"]
    assert stats["used"]["fixed"][0]==A.BUDGET["fixed"]
    assert not torch.backends.cuda.matmul.allow_tf32
    checks=verify(net,states,bank)
    weights=write_state(stem.with_suffix(".pt"),states)
    info=dict(code=code,source=digest,slot=slot,model=key,clock=stats,weights=weights,
              seconds=seconds,checks=checks,peak=torch.cuda.max_memory_allocated(),
              start=t0,total=time.time()-t0,gpu=residency(slot%4))
    R.put(stem.with_suffix(".json"),R.encode(info))
    return info


def observations(root,group,slot):
    previous_code=A.CODES[group]
    origin=root.parent/("job"+previous_code[:10])
    folder=origin/"access"
    stamp=R.read(folder/"available.json")
    done=R.read(origin/f"out/{slot}/complete.json")
    assert stamp["code"]==done["code"]==previous_code
    fname=folder/"readings.npy"
    sig=R.checksum(fname)
    assert stamp["readings"]==done["readings"]==sig
    v=np.load(fname,allow_pickle=False)
    assert v.shape==(A.SIZES[group],A.WIDTH) and v.dtype==np.float32 and np.isfinite(v).all()
    return F.F.expand(torch.as_tensor(v,device="cuda")),sig


def insert(root,group,slot,key,clock,info,run):
    path=F.path(root,group,slot,key,clock)
    if not path.with_suffix(".json").exists():
        pred,t=run()
        F.save(path,key,A.SIZES[group],pred,dict(info,times=t,group=group,clock=clock,slot=slot))
        print("output",slot,key,clock,group,flush=True)
    _,rec=F.read(path,key,A.SIZES[group])
    assert all(rec[k]==v for k,v in info.items())


def evaluate(root,slot,code,bank,source):
    settings()
    # No scoring targets are passed to the training or inference workers.
    runs={k:observations(root,k,slot)for k in A.SIZES}
    def meta(group):return dict(source=source,code=code,readings=runs[group][1])
    if slot==0:
        R.put(root/"influence.json",R.encode(bounded.audit(bank)))
    solver,about=F.fit_fixed(bank,slot)
    for g,(x,h)in runs.items():
        path=F.path(root,g,slot,A.STATIC[slot],"static")
        if path.with_suffix(".json").exists():
            F.read(path,A.STATIC[slot],len(x))
            continue
        insert(root,g,slot,A.STATIC[slot],"static",dict(meta(g),control=about),lambda:F.fixed(solver,x))
    del solver
    for key in A.schedule(slot):
        r=metadata(root,slot,key,code,source)
        states=torch.load(path_for(root,key,slot).with_suffix(".pt"),map_location="cuda")
        net=F.create(key,bank).to("cuda")
        for clock in A.CLOCKS:
            net.load_state_dict(states[clock],strict=True)
            for g,(x,h)in runs.items():
                insert(root,g,slot,key,clock,dict(meta(g),weights=r["weights"]),
                       lambda:F.predict(net,x,A.SEEDS[slot]))
        del net,states
    (root/"out"/str(slot)).mkdir(parents=True,exist_ok=True)
    R.put(root/"out"/str(slot)/"complete.json",R.encode(dict(source=source,code=code,
          slot=slot,readings={k:v for k,(_,v)in runs.items()},models=A.schedule(slot))))


def run(home,code,slot):
    import fcntl
    pinned(code)
    settings()
    assert slot in range(8) and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    root=home/("job"+code[:10])
    root.mkdir(exist_ok=True)
    print("queued",slot,code,time.time(),flush=True)
    with ready(home,slot), (root/f"claimed{slot}").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
        start=time.time()
        print("entered",slot,start,flush=True)
        from continuum25 import trial as T
        stop=threading.Event()
        monitor=threading.Thread(target=T.telemetry,args=(root/f"meter{slot}.csv",slot,stop),daemon=True)
        monitor.start()
        try:
            bank,digest=shared(root,slot,code)
            draws=set()
            faults=[]
            for j,key in enumerate(A.schedule(slot)):
                try:
                    info=train(root,slot,key,code,bank,digest)
                    draws.add(info["clock"]["draw"])
                    assert len(draws)==1
                except Exception:
                    traceback.print_exc()
                    faults.append(key)
                gc.collect()
                torch.cuda.empty_cache()
                print("trained",slot,j+1,len(A.FIT),key,len(faults),round(time.time()-start,1),flush=True)
            if faults:raise RuntimeError(faults)
            evaluate(root,slot,code,bank,digest)
            print("finished",slot,time.time()-start,flush=True)
        finally:
            stop.set()
            monitor.join(timeout=21.)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
