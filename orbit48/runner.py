"""Fit eight paired arms on the exact same source, GPU and clocks as H47."""
from pathlib import Path
import sys,time,gc,os,threading,traceback
import torch
from aperture47 import runner as U,forward as F
from continuum25 import trial as T
from span41.deploy import residency
from design43 import records as R
from . import response as Q

OVERLAY="5b062a40d5687c53dadac7d6f5c9e55b6cf091a07f578ad473c891a11d6dd5d4"
INFER="ebc6ae7cda72661e979e4d02ec913b413bce5cddad312609720a9bec9780ea0c"
LAYOUTS=("Cross",)
G=U.G
BASECLOCK=U.BASECLOCK


def pinned(home,code):
    root=home/("src"+code[:10])
    assert Path(__file__).resolve().parents[1]==root
    p=root/"pins.sha256"
    assert R.checksum(p)==R.digest(code)
    for line in p.read_text().splitlines():
        h,k=line.split("  ")
        assert R.checksum(root/k)==R.digest(h)
    U.pinned(home,OVERLAY)


def order(slot):
    keys=Q.NAMES
    return keys[slot:]+keys[:slot]


def previous(home,slot):
    # No concurrent GPU fits or inference. The extra movies have their own
    # inference lock. Acquire the shared GPU mutex before starting the clock.
    import fcntl
    paths=[F.root(home,INFER)/k/str(slot)/"complete.json"for k in F.COUNTS if k!="Stages"]
    stop=time.monotonic()+5400.
    while not all(p.exists()for p in paths):
        if time.monotonic()>stop:raise TimeoutError("H47 outputs")
        time.sleep(4)
    for p in paths:
        m=R.read(p)
        assert m["code"]==INFER and m["slot"]==slot
    f=(home/f"modal47{slot}.lock").open("a")
    fcntl.flock(f,fcntl.LOCK_EX)
    return f


def fit(home,code,slot):
    pinned(home,code)
    assert slot in range(8)and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    print("queued",slot,code,time.time(),flush=True)
    root=F.root(home,code)
    root.mkdir(exist_ok=True)
    with previous(home,slot):
        U.D.settings()
        assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
        start=time.monotonic()
        print("entered",slot,time.time(),flush=True)
        stop=threading.Event()
        mon=threading.Thread(target=T.telemetry,args=(root/f"meter{slot}.csv",slot,stop),daemon=True)
        mon.start()
        try:
            a,m=U.bank(F.root(home,F.BASE),"Cross")
            prior=R.read(F.root(home,F.MAIN)/f"complete{slot}.json")
            assert prior["inputs"]["Cross"]==m
            failures=[]
            torch.optim.AdamW([torch.nn.Parameter(torch.ones(8,device="cuda"))])
            for j,k in enumerate(order(slot)):
                try:
                    h=U.F.train(root,slot,"Cross_"+k,code,a,m["bank"],lambda:Q.Reader("Cross",k))
                    assert h["clock"]["draw"]==prior["draw"]
                    assert h["code"]==code and h["gpu"][0]==residency(slot%4)[0]
                except Exception:
                    traceback.print_exc()
                    failures.append(k)
                gc.collect()
                torch.cuda.empty_cache()
                print("trained",slot,j+1,k,len(failures),round(time.monotonic()-start,2),flush=True)
            if failures:raise RuntimeError(failures)
            R.put(root/f"complete{slot}.json",R.encode(dict(slot=slot,code=code,draw=prior["draw"],
                 models=order(slot),inputs=dict(Cross=m))))
            print("finished",slot,round(time.monotonic()-start,2),flush=True)
        finally:
            stop.set()
            mon.join(timeout=21.)


if __name__=="__main__":fit(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
