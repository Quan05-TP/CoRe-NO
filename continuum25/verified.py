"""Replace redundant eager execution after validating one full fit.

The old worker is unique on a device, and is a pilot from this same
run. Never modify a finalized result or transfer optimizer state.
"""
import hashlib,os,signal,sys,json,time
from pathlib import Path
import torch
from continuum25 import practice as P
OLD="edfcf45fb48f9883498e67d61ae437e0f49596723176ed21ecf83407bedba20c"
FAST="355db465bff147e6b0601f64bb1fb00dd23686fdd4fd1eaf65793325f48fedd5"
MODES=("Twelve","Thermal1Now","Cover","Shift","Pair","All","Greedy","Event")


def check(arc,code):
    data=arc/"pins.sha256"
    assert hashlib.sha256(data.read_bytes()).hexdigest()==code
    for line in data.read_text().splitlines():
        assert hashlib.sha256((arc/line[66:]).read_bytes()).hexdigest()==line[:64]


def prior(src,slot):
    matches=[]
    for f in Path("/proc").iterdir():
        if not f.name.isdigit():
            continue
        try:
            if (f/"cwd").resolve()!=src:
                continue
            a=(f/"cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
            if a!=["python","-Bu","-m","continuum25.practice","..",str(slot),"eager"]:
                continue
            if (f/"fd"/"1").resolve()!=src.parent/f"eager{slot}.log":
                continue
            matches.append(int(f.name))
        except (OSError,ValueError):
            continue
    if len(matches)>1:
        raise ValueError("multiple jobs")
    return matches


def discrepancy(z,r):
    u=z["history"]
    if len(r)!=len(u):
        raise ValueError("steps")
    e=0.
    for a,b in zip(u,r):
        assert a["steps"]==b["steps"]
        e=max(e,abs(a["loss"]-b["loss"]),max(abs(v-b["score"][k])for k,v in a["score"].items()))
    return e


def main(home,slot):
    assert slot in range(8)and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    old=home/("src"+OLD[:10])
    src=home/("src"+FAST[:10])
    check(src,FAST)
    check(old,OLD)
    assert Path(P.__file__).resolve()==src/"continuum25"/"practice.py"
    job=prior(old,slot)
    print("prior",job,flush=True)
    dev=home/("practice_"+OLD[:10])
    dest=home/("practice_"+FAST[:10])
    dest.mkdir(exist_ok=True)
    mode=MODES[slot]
    ids=P.I.arrays()[mode]
    gpu=torch.cuda.get_device_name()
    assert "A800"in gpu
    print("start",slot,mode,gpu,flush=True)
    data,meta=P.read(home/"bank",ids,0,224,"cuda")
    held,proof=P.read(home/"bank",ids,224,4,"cuda")
    v=[P.feed(t)for t in held]
    feed=P.devcases(old,ids,"cuda")
    print("inputs",mode,torch.cuda.memory_allocated(),flush=True)
    for run in range(3):
        seed=282993+run*952647
        for a in range(len(P.ARMS)):
            arm=P.ARMS[(a+run*3)%len(P.ARMS)]
            name=f"{mode}_{run}_{arm}.json"
            f=dest/name
            g=dev/name
            if f.exists():
                q=json.loads(f.read_bytes())
                assert q["code"]==FAST and q["meta"]==meta and q["proof"]==proof
                continue
            print("begin",mode,seed,arm,flush=True)
            model,r=P.train(data,feed,v,arm,seed,graph=True)
            z=dict(code=FAST,driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),meta=meta,proof=proof,mode=mode,arm=arm,seed=seed,
                   version=str(torch.__version__),graph=True,device=gpu,
                   parameters=sum(p.numel()for p in model.parameters()),history=r)
            if g.exists():
                before=json.loads(g.read_bytes())
                assert before["code"]==OLD and not before["graph"]
                assert all(before[k]==z[k]for k in ("meta","proof","mode","arm","seed","version","device","parameters"))
                error=discrepancy(before,r)
                z.update(replay=error,oldFile=hashlib.sha256(g.read_bytes()).hexdigest())
                print("replay",mode,seed,arm,error,flush=True)
                if error>1.e-5 and a==0 and run==0:
                    raise ArithmeticError("differences in full run")
            elif run==0 and a==0:
                raise ValueError("no reference")
            P.publish(f,z)
            del model
            if a==0 and run==0 and job and prior(old,slot)==job:
                # This process belongs to our own launch and only runs
                # this development screen. The full new plan includes
                # the in-progress entry. Preserve its previous logs.
                os.kill(job[0],signal.SIGTERM)
                print("retired equivalent pilot",job,flush=True)
    print("screen complete",slot,mode,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
