"""Replace only fits that ran out of preallocated indices before the time cap."""
import sys,time,os,traceback,threading,gc
from pathlib import Path
import torch
from design43 import records as R
from span41.deploy import path_for,residency,write_state,tick
from . import geometry as A,deploy as D,reserve,baseline
from .deploy import pinned,settings,verify,metadata

BASE="77136338b68eba7c478163fa64de36e38d5b97f6bb5c1a460671d7f7fead2679"
EXTRA=dict(A.BUDGET,maximum=524288)


def previous(home,slot):
    import fcntl
    lock=(home/f"base46{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    log=(home/f"base46{slot}.log").read_text()
    assert f"trained {slot} {len(A.BASIC)*3} {len(A.BASIC)*3} "in log
    root=home/("job"+BASE[:10])
    missing=[]
    ref=set()
    for k,p in A.order(slot):
        tag=p+"_"+k
        if not path_for(root,tag,slot).with_suffix(".json").exists():
            missing.append((k,p))
            continue
        q=metadata(root,slot,tag,BASE,R.read(root/"shared"/(p+".json"))["bank"])
        ref.add(q["clock"]["draw"])
    assert len(ref)==1 and len(missing)==log.count("RuntimeError: incomplete budget")
    return lock,missing,ref.pop()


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
    net,stats,states=reserve.fit(factory,bank,A.SEEDS[slot],**EXTRA)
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



def run(home,code,slot):
    import fcntl
    from continuum25 import trial as T
    pinned(code)
    settings()
    assert slot in range(8)and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    root=home/("job"+code[:10])
    root.mkdir(exist_ok=True)
    print("queued",slot,code,time.time(),flush=True)
    lock,missing,reference=previous(home,slot)
    start=time.time()
    with lock,(root/f"claimed{slot}").open("a")as mine:
        fcntl.flock(mine,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
        print("entered",slot,start,missing,flush=True)
        stop=threading.Event()
        monitor=threading.Thread(target=T.telemetry,args=(root/f"meter{slot}.csv",slot,stop),daemon=True)
        monitor.start()
        try:
            banks=home/("job"+BASE[:10])
            inputs={k:D.shared(banks,k)for k in A.LAYOUTS}
            torch.optim.AdamW([torch.nn.Parameter(torch.ones(8,device="cuda"))])
            errors=[]
            assert len({m["target"]for _,m in inputs.values()})==1
            for j,(kind,layout)in enumerate(missing):
                key=layout+"_"+kind
                bank,m=inputs[layout]
                try:
                    info=train(root,slot,key,code,bank,m["bank"],lambda:baseline.Reader(layout,kind))
                    assert info["clock"]["draw"]==reference
                except Exception:
                    traceback.print_exc()
                    errors.append(key)
                gc.collect()
                torch.cuda.empty_cache()
                print("trained",slot,j+1,len(missing),key,len(errors),round(time.time()-start,1),flush=True)
            if errors:raise RuntimeError(errors)
            R.put(root/f"complete{slot}.json",R.encode(dict(code=code,slot=slot,models=missing,
                    inputs={k:x[1]for k,x in inputs.items()},draw=reference)))
            print("finished",slot,time.time()-start,flush=True)
        finally:
            stop.set()
            monitor.join(timeout=21.)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
