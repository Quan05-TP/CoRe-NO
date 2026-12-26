"""One exclusive slot process on each of eight devices."""
import os,sys,io,gc,time,threading,traceback
from pathlib import Path
import numpy as np
import torch
from interval46 import geometry as G,deploy as D,finish as F,forward as V
from design43 import records as R
from span41.deploy import residency
from . import signals as S

OVERLAY="4f74b2a30c8f538a150ed32256f7b42eb85c3d1f48bd1527f1c6b95f640d03f7"
LAYOUTS=("Cross",)
PRIMARY="Cross"
REFS=G.BASIC+("DirectMix","Witness","Concord","GroupDeep","OddDeep","Vector")
ARCHIVES=tuple(V.COUNTS)+("Single","Diffuse","Stages")
BASECLOCK=F.EXTRA


def pinned(home,code):
    f=home/("src"+code[:10])
    assert Path(__file__).resolve().parents[1]==f
    p=f/"pins.sha256"
    assert R.checksum(p)==R.digest(code)
    for line in p.read_text().splitlines():
        h,k=line.split("  ")
        assert R.checksum(f/k)==R.digest(h)
    from orbit48 import runner as prev
    prev.pinned(home,"6be457463821ef7e91898a24c6fa2320e9b33d0d5040e7e13bcb06ebbb6a3b10")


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
        assert info["target"]==R.sha(a[:,75:].copy().tobytes())and a.shape==(215040,123)
        return torch.as_tensor(a,device="cuda"),info


def order(slot,names):
    return [(name,"Cross")for name in names[slot:]+names[:slot]]


def ready(home,slot):
    import fcntl
    stop=time.monotonic()+5400.
    files=[V.root(home,"e51fe0d69c490829dd2554081cfd7dbdbc5ad26994dff6587927fe1a6caf21d6")/k/str(slot)/"complete.json"for k in ARCHIVES]
    while not all(f.exists()for f in files):
        if time.monotonic()>stop:raise TimeoutError("H48 predictions")
        time.sleep(4)
    lock=(home/f"modal47{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    for key in ARCHIVES:
        path=V.root(home,"e51fe0d69c490829dd2554081cfd7dbdbc5ad26994dff6587927fe1a6caf21d6")/key/str(slot)/"complete.json"
        assert R.read(path)["slot"]==slot
    return lock


def build(p,k):
    from aperture47 import modal as M
    from orbit48 import response as Q
    if k=="Concord":return M.Study(p,k)
    if k in Q.NAMES:return Q.Reader(p,k)
    factory=V.B.Reader if k in G.BASIC else V.T.Reader
    return factory(p,k)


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
            draw=R.read(V.root(home,V.MAIN)/f"complete{slot}.json")["draw"]
            torch.optim.AdamW([torch.nn.Parameter(torch.ones(8,device="cuda"))])
            failures=[]
            todo=order(slot,names)
            for j,(k,p)in enumerate(todo):
                a,meta=inputs[p]
                tag=p+"_"+k
                try:
                    h=F.train(root,slot,tag,code,a,meta["bank"],lambda:factory(p,k))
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
