"""Paired A800 training, with immutable records for both budgets.

This stage reads the supervised study partition only. No development
metrics, held-out cases, calibration, test data or predictions are
used for saving the checkpoints. The outer job holds a per-card lock
throughout training. The previous stage keeps its lock until done.
"""
from pathlib import Path
import gc,hashlib,json,os,time,sys,subprocess,socket,traceback,threading
import numpy as np
import torch
from . import reader as R, strong as S, response as D, meter as M, tune as U
P,I,L=R.P,R.P.I,M.L
SEEDS=(982331,1208977,1413577,1660891,1926811,2193809,2311171,2409853)
MODES=I.MODES[:2]
BUDGETS=("time","fixed")
LIMIT=300.
FIXED=32768
BATCH=128
MAXIMUM=262144
NAMES=(
    "Response.Inward","Strong.Symmetric","Response.Direct","Response.Independent",
    "Reference.Perceptron","Strong.Cross","Reference.Fourier","Strong.Recurrent",
    "Response.Stationary","Response.NoPhase","Response.NoScale","Response.NoMap",
    "Reference.EncoderDecoder","Reference.Temporal","Reference.Attention","Reference.Local",
    "Strong.Direct","Strong.Projected","Strong.SymWide","Strong.Intensive",
    "Response.NoPair","Response.High","Response.Neutral","Response.NoStatic",
    "Reference.BranchTrunk","Reference.Operator","Reference.LinearLift","Reference.Unpaired",
    "Orbit.Orbit","Orbit.Global","Secant.Secant","Secant.Strong",
    "Lift.Lift","Lift.Free","Rate.Rate","Rate.Packet",
    "Evolution.Direct","Evolution.Cascade","Strong.Unweighted","Strong.SymNeutral",
    "Response.Wrong","Response.Response","Response.Free","Response.Low",
)


def jobs(slot):
    assert slot in range(8)
    j=slot//2
    # In blocks of 4 candidates, circulate all four card pairs through
    # all four candidates. Change the pairing between arm and seed on
    # the second pass. Each candidate/seed runs on the same node for
    # both geometries. One worker per GPU, no joint inference.
    picks=[]
    for cycle in range(2):
        for group in range(len(NAMES)//4):
            order=(0,2,1,3)if cycle else (0,1,2,3)
            for k in order:
                idx=(k+j+group+cycle)%4
                a=4*group+idx
                seed=SEEDS[4*cycle+(j+group+2*cycle)%4]
                picks.append((MODES[slot%2],NAMES[a],seed))
    return picks


def create(mode,arm,data=None):
    if mode not in MODES or arm not in NAMES:
        raise ValueError((mode,arm))
    key,name=arm.split(".")
    if key=="Strong":
        return S.build(mode,name,data)
    if key=="Response":
        return D.build(mode,name,data)
    return R.create(mode,arm,data)


def root(home,code):
    return home/("trial_"+code[:10])


def filename(folder,mode,arm,seed):
    return folder/f"{mode}_{seed}_{arm}.json"


def statefile(path,budget):
    assert budget in BUDGETS
    return path.with_suffix("."+budget+".pt")


def read_record(f,code,item,slot,verify=True):
    q=json.loads(f.read_bytes())
    if (q["code"]!=code or tuple(q[k]for k in ("mode","arm","seed"))!=item or
        q["slot"]!=slot or q["clock"]["limit"]!=LIMIT or q["clock"]["fixed"]!=FIXED or
        set(q["weights"])!=set(BUDGETS)or q["clock"]["seed"]!=item[2]):
        raise ValueError("trial identity")
    if verify:
        for b,h in q["weights"].items():
            if M.sha(statefile(f,b))!=h:
                raise ValueError("wrong checkpoint")
    return q


def model_fit(mode,arm,seed,data,device="cuda",**kw):
    obj=None
    def factory():
        nonlocal obj
        m,obj=create(mode,arm,data)
        return m
    def loss(x,y,u,m):
        return obj(x,y,u,m)
    return M.fit(factory,loss,data,seed,device=device,**kw)


@torch.no_grad()
def sanity(model,data):
    model.eval()
    for z in data:
        x=z[:17,0,:75]
        a,b=model(x)
        if a.shape!=(len(x),160)or b.shape[1]<6 or not torch.isfinite(a).all()or not torch.isfinite(b).all():
            raise ValueError("invalid prediction")
        u,v=model(x.flip(0))
        if (not torch.allclose(a,u.flip(0),rtol=.003,atol=.003)or
            not torch.allclose(b[:,:6],v.flip(0)[:,:6],rtol=.003,atol=.003)):
            raise ArithmeticError("permutation check failed")
    return True


def train(home,code,slot,index,item,data,metrics):
    mode,arm,seed=item
    file=filename(root(home,code),*item)
    if file.exists():
        q=read_record(file,code,item,slot)
        if q["source"]!=metrics or q["index"]!=index:
            raise ValueError("training digest")
        print("verified",index,*item,flush=True)
        return
    print("begin",index,*item,time.time(),flush=True)
    torch.cuda.reset_peak_memory_stats()
    start=time.time()
    m,clock,states=model_fit(mode,arm,seed,data,fixed=FIXED,maximum=MAXIMUM,
                             batch=BATCH,limit=LIMIT,quantum=512)
    end=time.time()
    weights={}
    for k in BUDGETS:
        m.load_state_dict(states[k],strict=True)
        sanity(m,data)
        weights[k]=M.save(statefile(file,k),states[k])
    q=dict(code=code,mode=mode,arm=arm,seed=seed,source=metrics,slot=slot,index=index,
           node=socket.gethostname(),device=torch.cuda.get_device_name(),
           start=start,end=end,version=str(torch.__version__),cuda=str(torch.version.cuda),
           peak=torch.cuda.max_memory_allocated(),clock=clock,weights=weights)
    P.publish(file,q)
    print("saved",index,*item,clock["used"]["time"][0],
          round(clock["used"]["fixed"][1],2),int(q["peak"]/1.e6),flush=True)


def telemetry(path,slot,stop):
    with path.open("a",buffering=1)as o:
        while not stop.is_set():
            try:
                print("%.5f,"%time.time(),U.sensors(slot),file=o,flush=True)
            except (OSError,subprocess.TimeoutExpired)as e:
                print("miss",int(time.time()),type(e).__name__,file=o,flush=True)
            stop.wait(29.9)


def pinned(home,code):
    folder=Path(P.__file__).resolve().parents[1]
    assert folder==home/("src"+code[:10])
    f=folder/"pins.sha256"
    if M.sha(f)!=code:
        raise ValueError("bundle identity")
    for line in f.read_text().splitlines():
        h,p=line.split("  ")
        if M.sha(folder/p)!=h:
            raise ValueError(p)


def main(home,code,slot):
    import fcntl
    assert os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    pinned(home,code)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    gpu=torch.cuda.get_device_name()
    assert "A800"in gpu
    mode=MODES[slot%2]
    here=root(home,code)
    here.mkdir(exist_ok=True)
    t=time.monotonic()
    tasks=jobs(slot)
    print("start",slot,gpu,code,mode,len(tasks),time.time(),flush=True)
    data=[]
    meta={}
    for family in I.FAMILIES:
        z,h=L.draw(home,"study",family,mode,"cuda",verify=True)
        data.append(z)
        meta[family]=[list(z.shape),h]
        print("loaded",family,len(z),int(time.monotonic()-t),flush=True)
    meta["positions"]=I.tag(I.arrays()[mode])
    torch.cuda.synchronize()
    # Warm up the common optimizer import. No updates on any data.
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(8,device="cuda"))],lr=M.LR)
    print("ready",slot,mode,U.sensors(slot),int(time.monotonic()-t),flush=True)
    failed=[]
    with (home/f"sixth{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print("acquired",slot,mode,U.sensors(slot),time.time(),flush=True)
        stop=threading.Event()
        monitor=threading.Thread(target=telemetry,args=(here/f"meter{slot}.csv",slot,stop),daemon=True)
        monitor.start()
        try:
            for i,item in enumerate(tasks):
                try:
                    train(home,code,slot,i,item,data,meta)
                except Exception as e:
                    traceback.print_exc()
                    print("fault",i,*item,type(e).__name__,flush=True)
                    failed.append(i)
                    if not torch.isfinite(data[0][0]).all():
                        raise
                gc.collect()
                print("progress",slot,i+1,len(tasks),len(failed),int(time.monotonic()-t),flush=True)
        finally:
            stop.set()
            monitor.join(timeout=9.)
    print("finished",slot,len(tasks),failed,flush=True)
    if failed:
        raise RuntimeError(failed)


def check():
    assert len(NAMES)==len(set(NAMES))==44
    tasks=[row for j in range(8)for row in jobs(j)]
    assert len(tasks)==len(set(tasks))==704
    assert set(tasks)=={(m,a,s)for m in MODES for a in NAMES for s in SEEDS}
    for slot in (0,2,4,6):
        a=jobs(slot)
        b=jobs(slot+1)
        assert [v[1:]for v in a]==[v[1:]for v in b]
        assert len({v[1]for v in a})==len(NAMES)
        print(slot,len(a),a[:2],a[-1])
    print("expected",len(tasks),2*len(tasks))


def test():
    torch.set_num_threads(1)
    check()
    for mode in MODES:
        S.check(mode,NAMES,create)
    # A short CPU replay also checks restoration of two different
    # checkpoints for structurally different methods.
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(8))],lr=M.LR)
    torch.manual_seed(31835)
    data=[torch.randn(31,4,235)*.035 for _ in range(3)]
    data[-1][:,:,:75]+=.5
    for k in ("Response.Inward","Strong.Symmetric","Strong.Cross","Reference.Fourier"):
        m,clock,both=model_fit(MODES[0],k,SEEDS[0],data,"cpu",
                        fixed=32,maximum=1024,batch=3,limit=5.25,quantum=16)
        for state in both.values():
            u,_=create(MODES[0],k,None)
            u.load_state_dict(state,strict=True)
            sanity(u,data)
        print(k,clock["used"],clock["draw"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="test":
        test()
    elif sys.argv[1]=="check":
        check()
    else:
        check()
        main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
