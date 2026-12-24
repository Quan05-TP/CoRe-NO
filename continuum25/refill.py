"""Resume only missing development rows. Verify all old weights."""
from pathlib import Path
import gc,os,sys,json,time,torch
from . import tune as U,invariance as V
C,L,R,P,M,sensors,jobs,STEPS,MODES=U.C,U.L,U.R,U.P,U.M,U.sensors,U.jobs,U.STEPS,U.MODES
OLD="a98c4a6152100458a9b0d8e0fede5e0e3e1416104dc65115405816da2dfbfd9f"
DEV=U.DEV


def fit(home,code,data,meta,dev,held,slot,arm,seed,steps):
    mode=MODES[slot%2]
    file=home/("tune_"+code[:10])/f"{mode}_{seed}_{arm}.json"
    file.parent.mkdir(exist_ok=True)
    old=home/("tune_"+OLD[:10])/file.name
    if file.exists():
        a=json.loads(file.read_bytes())
        if a["code"]!=code or a["meta"]!=meta or M.sha(file.with_suffix(".pt"))!=a["weights"]:
            raise ValueError("identity")
        return
    if old.exists():
        row=json.loads(old.read_bytes())
        if (row["code"]!=OLD or row["meta"]!=meta or row["slot"]!=slot or
           (row["mode"],row["arm"],row["seed"])!=(mode,arm,seed)or
           row["clock"]["fixed"]!=steps or M.sha(old.with_suffix(".pt"))!=row["weights"]):
            raise ValueError("old identity")
        print("reuse",slot,arm,flush=True)
        net,_=R.create(mode,arm,None)
        net.load_state_dict(torch.load(old.with_suffix(".pt"),map_location="cpu",weights_only=True))
        net=net.cuda().eval()
        row.update(original=OLD,code=code)
        if not file.with_suffix(".pt").exists():
            import shutil
            shutil.copyfile(old.with_suffix(".pt"),file.with_suffix(".pt"))
        if M.sha(file.with_suffix(".pt"))!=row["weights"]:
            raise ValueError("linked checksum")
    else:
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
        key=M.save(file.with_suffix(".pt"),net.state_dict())
        history=[dict(steps=steps,elapsed=r["used"]["fixed"][1],
                      score=P.evaluate(net,dev,held),util=sensors(slot))]
        payload=r
        del both
        row=dict(mode=mode,seed=seed,arm=arm,meta=meta,slot=slot,code=code,history=history,
                 device=torch.cuda.get_device_name(),version=str(torch.__version__),clock=payload,
                 weights=key,parameters=sum(t.numel()for t in net.parameters()))

    row["checks"]=V.audit(net,[z[0][:113]for z in held])
    with V.precision(False):
        row["fp32"]=P.evaluate(net,(dev[0].contiguous(),dev[1]),[(x.contiguous(),y)for x,y in held])
    P.publish(file,row)
    print("written",slot,mode,arm,round(row["clock"]["used"]["fixed"][1],1),flush=True)


def main(home,code,slot,prior="sixth"):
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
    if slot in (0,5):
        # Lightweight pre-flight on the design partition while
        # development continues. Never overlap a timed trial.
        try:
            from . import trial
            with torch.no_grad():
                torch.manual_seed(111321)
                for name in ("Rate.Large","Lift.Lift","Response.Inward"):
                    m,_=(trial.create if name in trial.NAMES else R.create)(mode,name,[v[:512]for v in data])
                    print("preflight",name,flush=True)
                    V.audit(m.cuda(),[h[0][:113]for h in held])
                    del m
        except Exception:
            import traceback
            traceback.print_exc()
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
