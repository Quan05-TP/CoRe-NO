"""Fit independently on eight reserved slots, then evaluate sealed observations."""
import os,sys,time,gc,traceback,json,threading
from pathlib import Path
import torch
import numpy as np
from span41.deploy import pinned,residency,path_for,write_state,tick
from . import records as R,protocol as A,screen as S,clock as C,forward as F
from . import waves as W,laboratory as L,feedback as G,diversity as E


def ready(home,slot,timeout=18*3600):
    import fcntl
    path=home/f"real{slot}.log"
    done=home/("job"+A.BEFORE[:10])/"out"/str(slot)/"complete.json"
    start=time.monotonic()
    while True:
        if time.monotonic()-start>timeout:raise TimeoutError("H42 predictions")
        if path.is_file() and done.is_file():
            lines=path.read_text(errors="replace").splitlines()
            if lines and lines[-1].startswith(f"finished {slot} "):break
        time.sleep(5)
    lock=(home/f"measured42{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert path.read_text(errors="replace").splitlines()[-1].startswith(f"finished {slot} ")
    evidence=R.read(done)
    assert evidence["code"]==A.BEFORE and evidence["slot"]==slot
    return lock


def settings():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def build(root):
    # Common source. Each file is installed before its digest is returned.
    for location in ("physics","feedback"):
        if location=="feedback":
            with G.fresh():
                L.prepare(root/location,(0,))
                W.prepare(root/location,(0,))
        else:
            L.prepare(root/location,(0,))
            W.prepare(root/location,(0,))
    bank=E.bank(root,"cuda")
    assert bank.shape==(A.SOURCES,371)and torch.isfinite(bank).all()
    return bank


def shared(root,slot,code):
    import fcntl
    settings()
    src=root/"shared"
    src.mkdir(exist_ok=True)
    start=tick()
    path=src/"bank.npy"
    seal=src/"bank.json"
    created=False
    with (src/"source.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not seal.is_file():
            created=True
            bank=build(src)
            temp=path.with_suffix(".part")
            with temp.open("wb")as f:np.save(f,bank.cpu().numpy(),allow_pickle=False)
            del bank
            os.replace(temp,path)
            obj=dict(bank=R.checksum(path),code=code,created_by=slot,rows=A.SOURCES)
            R.put(seal,R.encode(obj))
    hdr=R.read(seal)
    digest=R.digest(hdr["bank"])
    assert R.checksum(path)==digest and hdr["code"]==code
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
    net,stats,states=C.fit(lambda:S.create(key,bank),bank,A.SEEDS[slot],**A.BUDGET)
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


def observations(root,code,timeout=17*3600):
    # Training is independent of network transfer and cannot open the
    # evaluator's reports until a code-bound input receipt is installed.
    folder=root/"access"
    seal=folder/"available.json"
    start=time.monotonic()
    while not seal.is_file():
        if time.monotonic()-start>timeout:raise TimeoutError("history")
        time.sleep(7.)
    proof=R.read(seal)
    assert proof["code"]==code and proof["protocol"]==R.pin(A.manifest())
    digest=R.digest(proof["readings"])
    path=folder/"readings.npy"
    assert R.checksum(path)==digest
    a=np.load(path,allow_pickle=False)
    assert a.shape==(A.RECORDS,A.WIDTH) and np.isfinite(a).all() and a.dtype==np.float32
    return F.expand(torch.as_tensor(a,device="cuda")),digest


def evaluate(root,slot,code,bank,source):
    settings()
    x,readings=observations(root,code)
    print("access",slot,readings,time.time(),flush=True)
    common=dict(code=code,source=source,readings=readings,slot=slot)
    # Each deterministic classical reader fitted once on a GPU.
    if slot<4:
        key=A.STATIC[slot+3]
        stem=R.forecasts(root,-1,key,"static")
        if not stem.with_suffix(".json").exists():
            data,s=F.classical(F.classical_data(bank),x,key)
            R.store(stem,key,dict(common,clock="static",times=s),data)
            print("static",slot,key,s,flush=True)
        R.recover(stem,key)
    for key in A.roster(slot):
        fit=metadata(root,slot,key,code,source)
        states=torch.load(path_for(root,key,slot).with_suffix(".pt"),map_location="cuda")
        net=S.create(key,bank).to("cuda")
        for clock in A.CLOCKS:
            stem=R.forecasts(root,slot,key,clock)
            if stem.with_suffix(".json").is_file():
                _,v=R.recover(stem,key)
                assert all(v[k]==z for k,z in common.items())and v["weights"]==fit["weights"]
                continue
            net.load_state_dict(states[clock],strict=True)
            data,times=F.predict(net,x,A.SEEDS[slot])
            R.store(stem,key,dict(common,clock=clock,weights=fit["weights"],times=times),data)
            print("output",slot,key,clock,round(sum(times.values()),4),flush=True)
            del data
        del net,states
    R.put(root/"out"/str(slot)/"complete.json",R.encode(dict(common,models=A.roster(slot))))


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
            for j,key in enumerate(A.roster(slot)):
                try:
                    info=train(root,slot,key,code,bank,digest)
                    draws.add(info["clock"]["draw"])
                    assert len(draws)==1
                except Exception:
                    traceback.print_exc()
                    faults.append(key)
                gc.collect()
                torch.cuda.empty_cache()
                print("trained",slot,j+1,len(A.MODELS),key,len(faults),round(time.time()-start,1),flush=True)
            if faults:raise RuntimeError(faults)
            evaluate(root,slot,code,bank,digest)
            print("finished",slot,time.time()-start,flush=True)
        finally:
            stop.set()
            monitor.join(timeout=21.)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
