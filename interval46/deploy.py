"""Train three layouts independently. Never read a real target or report."""
import os,sys,time,gc,traceback,threading,io
from pathlib import Path
import torch
import numpy as np
from span41.deploy import pinned as prior_pin,residency,path_for,write_state,tick
from design43 import records as R,clock as C
from . import geometry as A,baseline,simulate


def pinned(code):
    src=Path(__file__).resolve().parents[1]
    file=src/"pins.sha256"
    assert R.checksum(file)==R.digest(code)
    for row in file.read_text().splitlines():
        h,k=row.split("  ")
        assert R.checksum(src/k)==R.digest(h)
    assert prior_pin(A.PRIOR)==src.parent/("src"+A.PRIOR[:10])


def ready(home,slot,timeout=18*3600):
    import fcntl
    path=home/f"kernel{slot}.log"
    done=home/("job"+A.PRIOR[:10])/"out"/str(slot)/"complete.json"
    start=time.monotonic()
    while True:
        if time.monotonic()-start>timeout:raise TimeoutError("H45 predictions")
        if path.is_file() and done.is_file():
            lines=path.read_text(errors="replace").splitlines()
            if lines and lines[-1].startswith(f"finished {slot} "):break
        time.sleep(5)
    lock=(home/f"ensemble45{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert path.read_text(errors="replace").splitlines()[-1].startswith(f"finished {slot} ")
    evidence=R.read(done)
    assert evidence["code"]==A.PRIOR and evidence["slot"]==slot
    return lock


def settings():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def shared(root,layout):
    import fcntl
    path=root/"shared"
    path.mkdir(exist_ok=True)
    p=path/(layout+".npy")
    seal=p.with_suffix(".json")
    with p.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not seal.exists():
            a=simulate.source(layout).cpu().numpy()
            g=io.BytesIO()
            np.save(g,a,allow_pickle=False)
            R.put(p,g.getvalue())
            R.put(seal,R.encode(dict(layout=layout,bank=R.checksum(p),
                target=R.sha(a[:,75:].copy().tobytes()))))
        meta=R.read(seal)
        assert R.checksum(p)==meta["bank"] and meta["layout"]==layout
        a=np.load(p,allow_pickle=False)
        assert a.shape==(215040,123) and a.dtype==np.float32 and np.isfinite(a).all()
        assert meta["target"]==R.sha(a[:,75:].copy().tobytes())
    return torch.as_tensor(a,device="cuda"),meta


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
        x=bank[::3360,:75].contiguous()
        y=net(x)
        y2=net(x.flip(0)).flip(0)
        assert torch.isfinite(y).all()and torch.isfinite(y2).all()
        error=((y-y2).abs()/(1.+y.abs())).max()
        assert y.shape==(64,3,16) and error<.001
        checks.append([clock,float(y.abs().max()),float(error)])
    return checks


def train(root,slot,key,code,bank,digest,factory):
    stem=path_for(root,key,slot)
    stem.parent.mkdir(exist_ok=True)
    if stem.with_suffix(".json").is_file():
        return metadata(root,slot,key,code,digest)
    settings()
    torch.cuda.reset_peak_memory_stats()
    print("begin",key,time.time(),flush=True)
    t0=time.time()
    start=tick()
    net,stats,states=C.fit(factory,bank,A.SEEDS[slot],**A.BUDGET)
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



def worker(home,code,slot,roster,make,previous,banks=None):
    import fcntl
    from continuum25 import trial as T
    settings()
    assert slot in range(8)and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    root=home/("job"+code[:10])
    if banks is None:banks=root
    root.mkdir(exist_ok=True)
    print("queued",slot,code,time.time(),flush=True)
    with previous(home,slot), (root/f"claimed{slot}").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
        start=time.time()
        print("entered",slot,start,flush=True)
        stop=threading.Event()
        monitor=threading.Thread(target=T.telemetry,args=(root/f"meter{slot}.csv",slot,stop),daemon=True)
        monitor.start()
        try:
            inputs={k:shared(banks,k)for k in A.LAYOUTS[slot%3:]+A.LAYOUTS[:slot%3]}
            assert len({m['target']for _,m in inputs.values()})==1
            torch.optim.AdamW([torch.nn.Parameter(torch.ones(8,device="cuda"))])
            draws=set()
            faults=[]
            for j,(kind,layout)in enumerate(roster):
                bank,m=inputs[layout]
                key=layout+"_"+kind
                try:
                    info=train(root,slot,key,code,bank,m["bank"],lambda:make(layout,kind))
                    draws.add(info["clock"]["draw"])
                    assert len(draws)==1
                except Exception:
                    traceback.print_exc()
                    faults.append(key)
                gc.collect()
                torch.cuda.empty_cache()
                print("trained",slot,j+1,len(roster),key,len(faults),round(time.time()-start,1),flush=True)
            if faults:raise RuntimeError(faults)
            R.put(root/f"complete{slot}.json",R.encode(dict(code=code,slot=slot,models=roster,
                    inputs={k:x[1]for k,x in inputs.items()},draw=next(iter(draws)))))
            print("finished",slot,time.time()-start,flush=True)
        finally:
            stop.set()
            monitor.join(timeout=21.)


def run(home,code,slot):
    pinned(code)
    worker(home,code,slot,A.order(slot),baseline.Reader,ready)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
