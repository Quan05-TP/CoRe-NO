"""Paired GPU run. No curator files or test labels in this process."""
import os,sys,time,gc,subprocess,traceback,json
from hashlib import sha256
from pathlib import Path
import torch
import numpy as np
from relay35 import study,source
from . import stream,prepare as P


SEEDS=(3610811,3610817,3610823,3610831,3610843,3610849,3610853,3610859)
CLOCKS=("fixed","time")
BUDGET=dict(steps=32768,batch=128,limit=300.,quantum=512,lr=.00041)
RECORDS=10620
PROFILES=("native","contrast")
FAMILIES=(118784,135168,190464)
COMMON=("March","Transport","Regress","SymWide","LiftNative","PastWideDirect",
        "Conv","Fourier","DeepONet","Attention")
RECENT=("TravelTrim","TravelBig","JetTime","NoVector","FlowJet","Cues",
        "DispDirect","RelayNative","ShellDirect","FloorAux")
SELECT=("Branch","BranchFree","BranchDirect","BranchFlat",
        "Aperture","ApertureFree","ApertureDirect","AperturePast")
ACTIVE=("Chart","ChartPure","ChartFast","ChartMix","ChartLoose","ChartDirect",
        "ChartLinear","ChartZero","ChartNoFit","ChartBackward","ChartNoFlow","ChartNoLag")
MODELS=ACTIVE+COMMON+SELECT+RECENT
assert len(MODELS)==len(set(MODELS))==40
assert len(set(SEEDS))==8


def roster(slot):
    return MODELS[(slot*7)%len(MODELS):]+MODELS[:(slot*7)%len(MODELS)]


def pinned(code):
    here=Path(__file__).resolve().parents[1]
    pins=here/"pins.sha256"
    assert P.filehash(pins)==code and len(code)==64
    for line in pins.read_text().splitlines():
        h,k=line.split("  ")
        assert P.filehash(here/k)==h
    return here


def ready(home,slot,timeout=18*3600):
    # No GPU operation before the preceding evaluation has explicitly
    # completed. Hold the previous job mutex during this experiment.
    import fcntl
    path=home/f"decide{slot}.log"
    start=time.monotonic()
    poll=0
    while True:
        if time.monotonic()-start>timeout:raise TimeoutError("H31 evaluation")
        if path.is_file():
            lines=path.read_text(errors="replace").splitlines()
            if lines and lines[-1].startswith(f"finished {slot} 0 [] "):break
            if poll%100==0:print("waiting",slot,time.time(),flush=True)
        poll+=1
        time.sleep(7)
    lock=(home/f"twentieth{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert path.read_text(errors="replace").splitlines()[-1].startswith(f"finished {slot} 0 [] ")
    return lock


def path_for(root,name,slot):
    return root/"models"/f"{name}_{slot}"


def write_state(path,obj):
    tmp=path.with_suffix(".part"+str(os.getpid()))
    torch.save(obj,tmp)
    os.replace(tmp,path)
    return P.filehash(path)


def recover(stem,code,name,slot,digest):
    path=stem.with_suffix(".json")
    info=json.loads(path.read_bytes())
    assert (info["code"],info["source"],info["model"],info["slot"])==(code,digest,name,slot)
    assert info["clock"]["seed"]==SEEDS[slot]
    assert info["parameters"]==BUDGET
    assert P.filehash(stem.with_suffix(".pt"))==info["weights"]
    return info


def tick():
    torch.cuda.synchronize()
    return time.monotonic()


def residency(device):
    q=subprocess.check_output(["nvidia-smi","-i",str(device),
          "--query-gpu=uuid,name,memory.used,utilization.gpu","--format=csv,noheader,nounits"],
          timeout=20).decode().strip().split(", ")
    assert "A800" in q[1]
    return [sha256(q[0].encode()).hexdigest()[:16],q[1],int(q[2]),int(q[3])]


@torch.no_grad()
def screen(net,states,bank):
    res=[]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    net.eval()
    rows=torch.cat([t[:12,0,:75]for t in bank])
    for b in CLOCKS:
        net.load_state_dict(states[b],strict=True)
        y=net(rows)[0]/40.
        a=net(rows[:5].flip(0))[0].flip(0)/40.
        e=((y[:5]-a).abs()/(1.+a.abs())).max()
        assert y.shape==(len(rows),160) and torch.isfinite(y).all() and e<.0005
        res.append([b,float(y.abs().max()),float(e)])
    return res


def train(root,slot,name,code,bank,digest):
    stem=path_for(root,name,slot)
    stem.parent.mkdir(parents=True,exist_ok=True)
    if stem.with_suffix(".json").is_file():
        info=recover(stem,code,name,slot,digest)
        print("verified",slot,name,flush=True)
        return info
    study.training()
    torch.cuda.reset_peak_memory_stats()
    t0=time.time()
    print("begin",slot,name,t0,flush=True)
    start=tick()
    net,meta,states=study.fit(name,bank,SEEDS[slot],**BUDGET)
    finish=tick()
    assert meta["used"]["time"][1]<=BUDGET["limit"]
    assert meta["used"]["fixed"][0]==BUDGET["steps"]
    checks=screen(net,states,bank)
    digest_state=write_state(stem.with_suffix(".pt"),states)
    info=dict(code=code,source=digest,model=name,slot=slot,parameters=BUDGET,
              clock=meta,weights=digest_state,start=t0,checks=checks,seconds=finish-start,
              total=time.time()-t0,gpu=residency(slot%4),peak=torch.cuda.max_memory_allocated())
    P.receipt(stem.with_suffix(".json"),info)
    return info


def shared(root,slot,code):
    start=time.time()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    digest=P.prepare(root/"sources",slot,code)
    common=time.time()
    study.training()
    bank=stream.train(P.paths(root/"sources"))
    torch.cuda.synchronize()
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(8,device="cuda"))],lr=BUDGET["lr"])
    a=residency(slot%4)
    rec=dict(start=start,digest=digest,slot=slot,code=code,gpu=a,
             counts=list(map(len,bank)),generate=common-start,load=time.time()-common,
             torch=str(torch.__version__),cuda=torch.version.cuda)
    assert tuple(rec["counts"])==FAMILIES
    P.receipt(root/f"gpu{slot}.json",rec)
    print("common",slot,digest,a,rec["load"],flush=True)
    return digest,bank


def run(home,code,slot,readings):
    import fcntl
    pinned(code)
    torch.set_num_threads(1)
    assert slot in range(8) and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    root=home/("job"+code[:10])
    root.mkdir(exist_ok=True)
    assert P.filehash(home/"external36"/"readings.npy")==readings
    print("queued",slot,code,readings,time.time(),flush=True)
    with ready(home,slot), (root/f"claimed{slot}").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
        start=time.time()
        print("entered",slot,start,flush=True)
        digest,bank=shared(root,slot,code)
        draws=set()
        faults=[]
        for j,name in enumerate(roster(slot)):
            try:
                info=train(root,slot,name,code,bank,digest)
                draws.add(info["clock"]["draw"])
                assert len(draws)==1
            except Exception:
                traceback.print_exc()
                faults.append(name)
            gc.collect()
            torch.cuda.empty_cache()
            print("trained",slot,j+1,len(MODELS),name,len(faults),round(time.time()-start,1),flush=True)
        if faults:raise RuntimeError(faults)
        from . import forward
        forward.run(home,root,slot,code,bank,digest,readings)
        print("finished",slot,time.time()-start,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
