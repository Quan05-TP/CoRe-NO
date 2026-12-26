"""One exclusive slot process on each of eight devices."""
import os,sys,gc,time,threading,traceback
from pathlib import Path
import numpy as np
import torch
from interval46 import geometry as G,deploy as D,finish as F,forward as V
from design43 import records as R
from span41.deploy import residency,path_for
from . import controls as C
from interior50 import runner as old,lift as L,signals as S
from interval46.finish import metadata,settings,write_state,tick,reserve

OVERLAY="50a10edd529c76642acd565612fd6e9eecf338f5e1144107bcaf63435b26d3d1"
PREVIOUS="d57c0da74217efaeb5f2507b1410689d1705326e6ffce7b6c7db2db4ce951022"
LAYOUTS=("Cross",)
PRIMARY="Cross"
REFS=C.ALL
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


bank=old.bank
order=old.order
draw_pin=old.draw_pin
train=old.train
build=C.build


def ready(home,slot):
    # Join H51 only after all of this slot's predictions are sealed.
    import fcntl
    files=[V.root(home,PREVIOUS)/k/str(slot)/"complete.json"for k in ARCHIVES]
    deadline=time.monotonic()+6100
    while not all(f.is_file()for f in files):
        if time.monotonic()>=deadline:raise TimeoutError("H51 predictions")
        time.sleep(3)
    lock=(home/f"infer51{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    for f in files:
        a=R.read(f)
        assert a["slot"]==slot and a["code"]==PREVIOUS
    return lock


def run(home,code,slot,names=REFS,factory=build,source=L.BASE):
    from continuum25 import trial as T
    pinned(home,code)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)and slot in range(8)
    print("queued",slot,code,time.time(),flush=True)
    root=V.root(home,code)
    src=root if source is None else V.root(home,source)
    root.mkdir(exist_ok=True)
    with ready(home,slot):
        assert src.name=="job1f609a742f" and (src/"shared"/"Cross.json").exists()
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
            prev=R.read(src/f"complete{slot}.json")
            assert prev["draw"]==draw and prev["inputs"]=={k:v[1]for k,v in inputs.items()}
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
