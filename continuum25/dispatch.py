"""Anonymous deployment of both checkpoints. No access to reference fields.

Only the first 75 values of an exterior row reach the predictor. Calibration
uses separate source simulations. Target examples are never used to adapt
the response or the confidence function, even without their labels.
"""
from pathlib import Path
import sys,os,time,json,gc,traceback
import numpy as np
import torch
from . import trial as T, material as E, calibrate as C, numerical as N, measure as A
from .invariance import compare
H,I=E.H,E.I
CLOSED="fe2031da27dc6b2497fb2766158280694af266c81801ae8f38eab970f5c406ae"
COUNT=H.FULL+E.SIZE
QUANTUM=512
AUX=("Direct","Cascade")


def sources(home,mode):
    return E.inputs(home/"external25",home/"deployment25",mode,CLOSED)


def root(home,code):
    return home/("forecast_"+code[:10])


def key(mode,arm,seed,budget):
    return f"{mode}_{seed}_{arm}_{budget}"


def stamp(device):
    return N.timestamp(device)


def dataloader(home,mode,device):
    x,y,signature=E.cal(home,mode)
    a=sources(home,mode)
    assert x.shape==(3*E.NTRAIN,75)and a.shape==(COUNT,75)
    z=torch.as_tensor(a,device=device)
    c=torch.as_tensor(x,device=device)
    target=C.core(torch.as_tensor(y,device=device))
    return (z,C.diagnose(z,mode),I.tag(a)),(c,C.diagnose(c,mode),target,signature)


def state(f):
    # Created by the committed training stage. Older PyTorch may not
    # yet support the weights_only keyword.
    try:
        return torch.load(f,map_location="cpu",weights_only=True)
    except TypeError:
        return torch.load(f,map_location="cpu")


def restore(saved,mode,arm,device):
    model,_=T.create(mode,arm)
    model.load_state_dict(saved,strict=True)
    model.to(device).eval()
    assert np.array_equal(model.core.cpu().numpy(),I.CORE)
    return model


def batches(model,x,primary=False):
    ys=[]
    qs=[]
    fs=[]
    for v in x.split(QUANTUM):
        assert v.is_contiguous()and v.shape[1]==75
        p,q=model(v)
        ys.append(p/40.)
        qs.append(q[:,:9 if primary else 6].contiguous())
        if primary:
            fs.append(q[:,9:169].contiguous()/40.)
    p,q=torch.cat(ys),torch.cat(qs)
    return p,q,torch.cat(fs)if primary else None


def operation(model,arm,forecast,cal,device):
    z,b,h=forecast
    x,a,y,g=cal
    # Common warm-up. Test isolation on source inputs only.
    check=compare(model,x[:17],False)
    t0=stamp(device)
    p,q,_=batches(model,x)
    start=stamp(device)
    law=C.fit(a,C.core(p),q[:,:6],y)
    predict=stamp(device)
    p,q,act=batches(model,z,arm==H.BUS)
    end=stamp(device)
    r=C.apply(b,C.core(p),q[:,:6],law)
    done=stamp(device)
    assert torch.isfinite(p).all()and torch.isfinite(q).all()
    fields=dict(deep=C.core(p).cpu().numpy(),factor=r[:,0].cpu().numpy(),
                strip=p[:H.FULL].cpu().numpy())
    if arm==H.BUS:
        assert torch.isfinite(act).all()and p.shape==act.shape
        fields.update(features=r.cpu().numpy(),logits=q.cpu().numpy(),
                      action=C.core(act).cpu().numpy())
    report=dict(cal_pass=start-t0,cal_fit=predict-start,predict=end-predict,
                adjustment=done-end,warm=check,amplitude=[float(s[0][1])for s in law],
                cap=[float(s[0][2])for s in law],rate=[s[-1].tolist()for s in law])
    return fields,report


def check_fields(arm,d,n=COUNT):
    shapes=dict(deep=(n,16),factor=(n,),strip=(min(n,H.FULL),160))
    if arm==H.BUS:
        shapes.update(features=(n,13),logits=(n,9),action=(n,16))
        assert np.array_equal(d["features"][:,0],d["factor"])
        assert np.all((d["features"][:,2:]>=0)&(d["features"][:,2:]<=1))
    assert set(d)==set(shapes)
    for k,v in shapes.items():
        if d[k].shape!=v or not np.isfinite(d[k]).all():
            raise ValueError((k,v))
    assert np.array_equal(d["strip"][:,I.CORE],d["deep"][:H.FULL])
    assert (d["factor"]>=0).all()and(d["factor"]<=1.5).all()


def issue(home,code,j,i,item,budget,forecast,cal,device):
    mode,arm,seed=item
    f=T.filename(T.root(home,H.TRAIN),*item)
    q=T.read_record(f,H.TRAIN,item,j,verify=False)
    assert q["index"]==i
    log=root(home,code)/(key(*item,budget)+".json")
    file=log.with_suffix(".npz")
    props=dict(code=code,slot=j,index=i,train=H.checksum(f),budget=budget,arm=arm,
               mode=mode,seed=seed,input=forecast[-1],cal=cal[-1],weights=q["weights"][budget])
    if log.exists():
        doc=json.loads(log.read_bytes())
        assert doc["data"]==H.checksum(file)and all(doc[k]==v for k,v in props.items())
        print("verified",i,log.name,flush=True)
        return
    src=T.statefile(f,budget)
    assert H.checksum(src)==props["weights"]
    t0=stamp(device)
    model=restore(state(src),mode,arm,device)
    t1=stamp(device)
    fields,stats=operation(model,arm,forecast,cal,device)
    check_fields(arm,fields)
    if file.exists():
        with np.load(file,allow_pickle=False)as z:
            assert set(z.files)==set(fields)and all(np.array_equal(z[k],v)for k,v in fields.items())
    else:
        H.dump(file,**fields)
    sig=H.receipt(log,dict(**props,**stats,load=t1-t0,data=H.checksum(file)))
    print("recorded",i,log.name,sig[:16],round(time.monotonic()-t0,3),flush=True)


def replay(home,code,mode,device):
    a=H.join(home/"external25",mode,E.EXTRA)
    for arm in AUX:
        seed=844031
        nm=f"{mode}_{seed}_{arm}"
        f=home/("evo_"+A.EVO[:10])/(nm+".json")
        r=json.loads(f.read_bytes())
        assert (r["code"],r["mode"],r["seed"],r["arm"])==(A.EVO,mode,seed,arm)
        ck=f.with_suffix(".pt")
        assert r["weights"]==H.checksum(ck)
        m,_=T.R.create(mode,"Evolution."+arm)
        m.net.load_state_dict(state(ck),strict=True)
        m.to(device).eval()
        p=C.core(batches(m,torch.as_tensor(a,device=device))[0]).cpu().numpy()
        assert np.isfinite(p).all()and p.shape==(H.FULL,16)
        out=root(home,code)/("replay_"+nm+".npz")
        if not out.exists():
            H.dump(out,mode=mode,arm=arm,input=I.tag(a),code=code,output=p,
                   weights=r["weights"],receipt=H.checksum(f))
        with np.load(out,allow_pickle=False)as z:
            assert np.array_equal(p,z["output"])and str(z["weights"])==r["weights"]
        print("replay",mode,arm,H.checksum(out),flush=True)


@torch.no_grad()
def main(home,code,slot):
    import fcntl
    assert os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    T.pinned(home,code)
    torch.set_num_threads(1)
    print("queued",slot,code,time.time(),flush=True)
    out=root(home,code)
    out.mkdir(exist_ok=True)
    mode=H.MODES[slot%2]
    with (home/f"seventh{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # Do not create a CUDA context until the entire previous process
        # released this device. Never interfere with a timed checkpoint.
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        assert "A800"in torch.cuda.get_device_name()
        print("ready",slot,mode,torch.cuda.get_device_name(),time.time(),flush=True)
        test,cal=dataloader(home,mode,"cuda")
        print("loaded",slot,mode,test[-1],cal[-1],flush=True)
        failed=[]
        for i,q in enumerate(T.jobs(slot)):
            for b in T.BUDGETS:
                try:
                    issue(home,code,slot,i,q,b,test,cal,"cuda")
                except Exception:
                    traceback.print_exc()
                    print("fault",i,q,b,flush=True)
                    failed.append((i,b))
            if i%8==7:
                gc.collect()
                print("progress",slot,i+1,len(failed),time.time(),flush=True)
        try:
            from .intervene import audit
            audit(home,code,slot,"cuda")
        except Exception:
            traceback.print_exc()
            failed.append(("frozen",slot))
        try:
            replay(home,code,I.MODES[slot],"cuda")
        except Exception:
            traceback.print_exc()
            failed.append(("replay",slot))
        if slot//2<len(N.NAMES):
            arm=N.NAMES[slot//2]
            try:
                N.run(home,mode,arm,test[0].cpu().numpy(),out,code)
            except Exception:
                traceback.print_exc()
                failed.append((arm,slot))
        print("finished",slot,len(failed),failed,time.time(),flush=True)
        if failed:
            raise RuntimeError(failed)


@torch.no_grad()
def test():
    torch.set_num_threads(1)
    torch.manual_seed(230)
    for mode in H.MODES:
        c=torch.randn(257,75)*.08
        z=torch.randn(593,75)*.08
        c[::2]+=.5
        z[::2]+=.5
        y=torch.randn(257,16)*.018
        cal=c,C.diagnose(c,mode),y,None
        test=z,C.diagnose(z,mode),None
        for j,arm in enumerate(T.NAMES):
            frames=[torch.randn(22,4,235)*.014 for _ in range(3)]
            frames[-1][:,:,:75]+=.5
            original,_=T.create(mode,arm,frames)
            model=restore(original.state_dict(),mode,arm,"cpu")
            fields,stats=operation(model,arm,test,cal,"cpu")
            check_fields(arm,fields,len(z))
            if j%8==0:
                print("verified",mode,arm,stats["predict"],flush=True)
        print("passed",mode,len(T.NAMES),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="test":
        test()
    else:
        main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
