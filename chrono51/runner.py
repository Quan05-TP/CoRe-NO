"""One exclusive slot process on each of eight devices."""
import os,sys,io,gc,time,threading,traceback
from pathlib import Path
import numpy as np
import torch
from interval46 import geometry as G,deploy as D,finish as F,forward as V
from design43 import records as R
from span41.deploy import residency,path_for
from . import signals as S
from law49 import response as H
from interior50 import runner as old,lift as L
from interval46.finish import metadata,settings,write_state,tick,reserve

OVERLAY="50a10edd529c76642acd565612fd6e9eecf338f5e1144107bcaf63435b26d3d1"
PREVIOUS="988938763233a0529c1fe10615f67e28210497be71d545412f6970369f6815d8"
LAYOUTS=("Cross",)
PRIMARY="Cross"
REFS=old.REFS+("Lift","Folded","DeepWide","SignedTrunk","Unblocked")
ARCHIVES=tuple(V.COUNTS)+("Single","Diffuse","Stages","Pressure","Porous")
BASECLOCK=F.EXTRA


def pinned(home,code):
    f=home/("src"+code[:10])
    assert Path(__file__).resolve().parents[1]==f
    p=f/"pins.sha256"
    assert R.checksum(p)==R.digest(code)
    for line in p.read_text().splitlines():
        h,k=line.split("  ")
        assert R.checksum(f/k)==R.digest(h)
    old.pinned(home,OVERLAY)


def bank(root,p):
    import fcntl
    path=root/"shared"
    path.mkdir(exist_ok=True)
    f=path/(p+".npy")
    seal=f.with_suffix(".json")
    with f.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not seal.is_file():
            a=S.source(p).cpu().numpy()
            b=io.BytesIO()
            np.save(b,a,allow_pickle=False)
            R.put(f,b.getvalue())
            R.put(seal,R.encode(dict(layout=p,bank=R.checksum(f),target=R.sha(a[:,75:].copy().tobytes()))))
        info=R.read(seal)
        assert info["bank"]==R.checksum(f)and info["layout"]==p
        a=np.load(f,allow_pickle=False)
        assert info["target"]==R.sha(a[:,75:].copy().tobytes())and a.shape==(S.TOTAL,123)
        return torch.as_tensor(a,device="cuda"),info


def order(slot,names):
    return [(name,"Cross")for name in names[slot:]+names[:slot]]


def ready(home,slot):
    import fcntl
    stop=time.monotonic()+5400.
    files=[V.root(home,PREVIOUS)/k/str(slot)/"complete.json"for k in ARCHIVES]
    while not all(f.exists()for f in files):
        if time.monotonic()>stop:raise TimeoutError("H50 predictions")
        time.sleep(4)
    lock=(home/f"porousRun50{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    for key in ARCHIVES:
        path=V.root(home,PREVIOUS)/key/str(slot)/"complete.json"
        assert R.read(path)["slot"]==slot
    return lock


def build(p,k):
    if k in old.REFS:return old.build(p,k)
    if k=="Unblocked":return Replay(p)
    return L.factory(p,k)


class Replay(H.Conditional):
    # Match OrbitFlow training. Do not apply its ray scaling at inference.
    def __init__(self,p):
        super().__init__(p,"OrbitFlow")

    def estimate(self,x):
        a=self.dispatch(x)
        return a[2],a[1]


def draw_pin(slot):
    from hashlib import sha256
    gen=torch.Generator(device="cuda").manual_seed(7*G.SEEDS[slot]+6)
    ids=torch.randint(S.TOTAL,(262144,BASECLOCK["batch"]),device="cuda",generator=gen)
    return sha256(ids[:BASECLOCK["fixed"]].cpu().numpy().tobytes()).hexdigest()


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
    net,stats,states=reserve.fit(factory,bank,G.SEEDS[slot],**BASECLOCK)
    seconds=tick()-start
    assert stats["used"]["time"][1]<=G.BUDGET["limit"]
    assert stats["used"]["fixed"][0]==G.BUDGET["fixed"]
    assert not torch.backends.cuda.matmul.allow_tf32
    checks=D.verify(net,states,bank[::10])
    weights=write_state(stem.with_suffix(".pt"),states)
    info=dict(code=code,source=digest,slot=slot,model=key,clock=stats,weights=weights,
              seconds=seconds,checks=checks,peak=torch.cuda.max_memory_allocated(),
              start=t0,total=time.time()-t0,gpu=residency(slot%4))
    R.put(stem.with_suffix(".json"),R.encode(info))
    return info



def run(home,code,slot,names=REFS,factory=build,source=None):
    from continuum25 import trial as T
    pinned(home,code)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)and slot in range(8)
    print("queued",slot,code,time.time(),flush=True)
    root=V.root(home,code)
    src=root if source is None else V.root(home,source)
    root.mkdir(exist_ok=True)
    with ready(home,slot):
        D.settings()
        assert torch.cuda.device_count()==1 and 'A800'in torch.cuda.get_device_name()
        print("entered",slot,time.time(),flush=True)
        t=time.monotonic()
        stop=threading.Event()
        mon=threading.Thread(target=T.telemetry,args=(root/f"meter{slot}.csv",slot,stop),daemon=True)
        mon.start()
        try:
            inputs={p:bank(src,p)for p in LAYOUTS}
            assert len({m["target"]for _,m in inputs.values()})==1
            draw=draw_pin(slot)
            torch.optim.AdamW([torch.nn.Parameter(torch.ones(8,device="cuda"))])
            failures=[]
            todo=order(slot,names)
            for j,(k,p)in enumerate(todo):
                a,meta=inputs[p]
                tag=p+"_"+k
                try:
                    h=train(root,slot,tag,code,a,meta["bank"],lambda:factory(p,k))
                    assert h["clock"]["draw"]==draw
                    assert h["code"]==code and h["gpu"][0]==residency(slot%4)[0]
                except Exception:
                    traceback.print_exc()
                    failures.append(tag)
                gc.collect()
                torch.cuda.empty_cache()
                print("trained",slot,j+1,len(todo),tag,len(failures),round(time.monotonic()-t,1),flush=True)
            if failures:raise RuntimeError(failures)
            R.put(root/f"complete{slot}.json",R.encode(dict(slot=slot,code=code,draw=draw,models=todo,
                        inputs={k:v[1]for k,v in inputs.items()})))
            print("finished",slot,round(time.monotonic()-t,2),flush=True)
        finally:
            stop.set()
            mon.join(timeout=21.)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
