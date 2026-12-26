"""Reuse trained models and their common source library after H41 releases a card."""
import os,sys,json,time
from pathlib import Path
import torch
from relay35 import study
from frontier36 import prepare as P
from span41 import stream
from span41.deploy import source,pinned,residency,tensors,recover,path_for
from .experiment import BEFORE,PREVIOUS,MODELS,RECORDS,plans


def previous(root):
    return root.parent/("job"+BEFORE[:10])


def ready(home,slot,timeout=18*3600):
    import fcntl
    path=home/f"span{slot}.log"
    done=home/("job"+BEFORE[:10])/"out"/str(slot)/"complete.json"
    start=time.monotonic()
    poll=0
    while True:
        if time.monotonic()-start>timeout:raise TimeoutError("H41 prediction")
        if path.is_file()and done.is_file():
            lines=path.read_text(errors="replace").splitlines()
            if lines and lines[-1].startswith(f"finished {slot} "):break
        if poll%100==0:print("waiting",slot,time.time(),flush=True)
        poll+=1
        time.sleep(7)
    lock=(home/f"orders41{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert path.read_text(errors="replace").splitlines()[-1].startswith(f"finished {slot} ")
    evidence=json.loads(done.read_bytes())
    assert evidence["code"]==BEFORE and evidence["slot"]==slot
    assert evidence["plans"]==[list(z)for z in plans(slot)]
    return lock


def reuse(root,slot):
    prior=previous(root)
    assert P.filehash(root.parent/("src"+BEFORE[:10])/"pins.sha256")==BEFORE
    for k in ("train1","train2","role1","role2","role3"):
        dest=prior/"prior"
        assert (dest/(k+".sha256")).is_file() and (dest/(k+".npy")).is_file()
    meta=json.loads((prior/f"gpu{slot}.json").read_bytes())
    assert meta["code"]==BEFORE and meta["gpu"][0]==residency(slot%4)[0]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    digest=P.check(source(root.parent),PREVIOUS)
    assert digest==meta["digest"]
    study.training()
    bank=stream.train(P.paths(source(root.parent)),root=prior)
    assert tensors(bank)==meta["bank"] and list(map(len,bank))==meta["counts"]
    print("reuse",slot,digest,time.time(),flush=True)
    return digest,bank


def run(home,code,slot,readings):
    import fcntl
    pinned(code)
    torch.set_num_threads(1)
    assert slot in range(8) and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    root=home/("job"+code[:10])
    root.mkdir(exist_ok=True)
    assert P.filehash(home/"external42"/"readings.npy")==readings
    print("queued",slot,code,readings,time.time(),flush=True)
    with ready(home,slot), (root/f"claimed{slot}").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
        start=time.time()
        print("entered",slot,start,flush=True)
        from continuum25 import trial as T
        import threading
        stop=threading.Event()
        monitor=threading.Thread(target=T.telemetry,args=(root/f"meter{slot}.csv",slot,stop),daemon=True)
        monitor.start()
        try:
            digest,bank=reuse(root,slot)
            from . import forward
            forward.run(home,root,slot,code,bank,digest,readings)
            print("finished",slot,time.time()-start,flush=True)
        finally:
            stop.set()
            monitor.join(timeout=21.)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
