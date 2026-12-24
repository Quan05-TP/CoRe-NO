"""Paired development on measured innovations and local transport.

Short A800 time trials for each reference and two seeds of the new
hypotheses. No reserve or calibration split. The training code used
on GPU can be checked against the repository by the bundle digest.
"""
from pathlib import Path
import json,sys,time,os,hashlib,subprocess,gc
import torch
import numpy as np
from . import reader as R,meter as M
P,C,L=R.P,R.C,M.L
DEV="edfcf45fb48f9883498e67d61ae437e0f49596723176ed21ecf83407bedba20c"
MODES=P.I.MODES[:2]
SEEDS=(549147,542392)
ARMS=("Rate.Rate","Lift.Lift","Lift.Free","Rate.Packet","Lift.Offset","Rate.NoTrace",
      "Rate.Large","Lift.NoPhase","Lift.Broad","Rate.NoBand","Rate.Signed","Lift.Hard",
      "Lift.Pure","Rate.Elastic","Rate.NoPhase","Lift.NoTrace","Rate.NoResidual","Lift.NoMix",
      "Lift.NoSign","Rate.Mixed","Rate.NoLevel","Lift.Penalized","Lift.NoCenter","Rate.Blend",
      "Rate.Static","Lift.Shallow","Lift.Extra","Rate.Bare","Lift.Zero","Rate.Frozen",
      "Rate.Single","Lift.Loose")
REFS=tuple("Reference."+k for k in R.B.NAMES)+("Evolution.Direct","Transit.Direct",
       "Orbit.Cartesian","Orbit.Orbit","Secant.Secant","Evolution.Readout")
STEPS=32768


def jobs(slot):
    # Pair each seed and both layouts with the same set of arms.
    # Rotate assignments within each node so that differences in
    # raw throughput don't always favor a certain geometry.
    seed=SEEDS[slot//4]
    parity=(slot//2)%2
    group=(0,1,0,1,1,0,1,0)
    picks=[arm for i,arm in enumerate(ARMS)if group[i%8]==parity]
    short=REFS[slot//2::4]
    return [(a,SEEDS[0],2048)for a in short]+[(name,seed,STEPS)for name in picks]


def sensors(slot):
    a=subprocess.run(["nvidia-smi","--id="+str(slot%4),
            "--query-gpu=index,utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits"],capture_output=True,timeout=6,text=True)
    return a.stdout.strip()


@torch.no_grad()
def validate(model,data):
    # Verify that broadcasting and masks cannot use nearby rows.
    for z in data:
        x=z[0][:113]
        a,b=model(x)
        p,q=model(x.flip(0))
        if not (torch.allclose(p.flip(0),a,atol=.0003,rtol=.0005)
                and torch.allclose(q.flip(0)[:,:6],b[:,:6],atol=.0003,rtol=.0005)):
            raise ArithmeticError("other histories")


def fit(home,code,data,meta,dev,held,slot,arm,seed,steps):
    mode=MODES[slot%2]
    file=home/("tune_"+code[:10])/f"{mode}_{seed}_{arm}.json"
    file.parent.mkdir(exist_ok=True)
    if file.exists():
        a=json.loads(file.read_bytes())
        if a["code"]!=code or a["meta"]!=meta or M.sha(file.with_suffix(".pt"))!=a["weights"]:
            raise ValueError("identity")
        return
    print("begin",mode,arm,seed,steps,flush=True)
    obj=None
    def factory():
        nonlocal obj
        net,obj=R.create(mode,arm,data)
        return net
    def objective(a,b,c,net):
        return obj(a,b,c,net)
    full=steps==STEPS
    net,r,both=M.fit(factory,objective,data,seed,fixed=steps,quantum=512 if full else 256,
                     limit=18. if full else 15.,maximum=65536)
    net.load_state_dict(both["fixed"])
    history=[dict(steps=steps,elapsed=r["used"]["fixed"][1],
                  score=P.evaluate(net,dev,held),util=sensors(slot))]
    payload=r
    del both
    validate(net,held)
    key=M.save(file.with_suffix(".pt"),net.state_dict())
    row=dict(mode=mode,seed=seed,arm=arm,meta=meta,slot=slot,code=code,history=history,
             device=torch.cuda.get_device_name(),version=str(torch.__version__),clock=payload,
             weights=key,parameters=sum(t.numel()for t in net.parameters()))
    P.publish(file,row)
    print("written",slot,mode,arm,round(payload["used"]["fixed"][1],1),
          *[round(history[-1]["score"][k],2)for k in ("Layer","Gauss","Plate","Pulse","plume1")],flush=True)


def main(home,code,slot,prior="fifth"):
    import fcntl
    assert slot in range(8)and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    assert Path(P.__file__).resolve()==home/("src"+code[:10])/"continuum25"/"practice.py"
    assert M.sha(Path(P.__file__).parents[1]/"pins.sha256")==code
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    mode=MODES[slot%2]
    gpu=torch.cuda.get_device_name()
    assert "A800"in gpu
    t=time.monotonic()
    print("start",slot,code,mode,gpu,sensors(slot),flush=True)
    data=[]
    meta={}
    held=[]
    for family in P.I.FAMILIES:
        z,h=L.draw(home,"study",family,mode,"cuda")
        data.append(z)
        meta[family]=[list(z.shape),h]
        u,h=L.draw(home,"design",family,mode,"cuda")
        zz=u.flatten(0,1)
        held.append((zz[:,:75],zz[:,75:]*40.))
        meta["hold"+family]=[list(u.shape),h]
        print("loaded",family,len(z),round(time.monotonic()-t,2),flush=True)
    original=C.prepare
    C.prepare=lambda x:x
    dev=P.devcases(home/("src"+DEV[:10]),P.I.arrays()[mode],"cuda")
    C.prepare=original
    print("ready",slot,mode,torch.cuda.memory_allocated(),sensors(slot),flush=True)
    with (home/f"{prior}{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print("acquired",slot,mode,sensors(slot),flush=True)
        for a,job in enumerate(jobs(slot)):
            try:
                fit(home,code,data,meta,dev,held,slot,*job)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                print("fault",job,type(exc).__name__,flush=True)
                if not torch.isfinite(data[0][0]).all():
                    raise
            gc.collect()
            print("progress",slot,a+1,len(jobs(slot)),int(time.monotonic()-t),flush=True)
    print("complete",slot,mode,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="test":
        for j in range(8):
            print(j,len(jobs(j)),jobs(j)[:2],jobs(j)[-2:])
        assert len(set((MODES[j%2],*u)for j in range(8)for u in jobs(j)))==160
    else:
        main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
