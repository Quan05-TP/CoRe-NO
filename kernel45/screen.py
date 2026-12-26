"""Factorial development comparison only. Exact 75 scalar accesses."""
from pathlib import Path
import time
import numpy as np
import torch
from alias44 import trials as T
from design43 import screen as S
from . import scatter as G

LABELS=("longImages","shortImages","longDiffuse","shortDiffuse","current","front",
        "shuffled","shuffledFront","roll0","roll1","roll2","pulse0","pulse1","pulse2",
        "eddy","scalar","swirl","tanh","delay0","delay1","delay2")
FAMILIES=("field","move","renew","rolls","pulse","swept","delay")
PARTS=(4,2,2,3,3,4,3)
SEEDS=(45611,45613,45617)
MASKS=("base","rich","transport","waves")


def setup():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def datasets(base):
    return np.r_[T.test_bank(),S.E.sample(base,"cuda")[0]]


def factory(name,bank):
    if name=="Resolve":
        from alias44.response import Reader
        return Reader(bank)
    if name.startswith("Dual"):
        from . import dual
        return dual.Reader(bank,name)
    if name in S.DIRECT or name in ("NoLong","DensePolicy"):return S.create(name,bank)
    from . import evidence as E
    return E.Reader(bank,name)


def metrics(data,p):
    y=data[:,355:].astype(float)
    z=p.astype(float)
    assert y.shape==z.shape==(9536,16) and np.isfinite(z).all()
    a=np.r_[np.arange(0,2048,256),np.arange(2048,9536,576)]
    norm=lambda r:np.linalg.norm(r,axis=1)
    total=np.add.reduceat(norm(y),a)
    def relative(r):
        return np.add.reduceat(norm(r),a)/total
    def profile(r):
        parts=np.split(r,np.cumsum(PARTS)[:-1])
        t=np.array([p.mean()for p in parts])
        return np.r_[r,t,t.mean()]
    k=(z*y).sum(1)/np.maximum(1.e-50,(z*z).sum(1))
    yield "risk",profile(relative(z-y))
    yield "oracleScale",profile(relative(z*np.maximum(k[:,None],0.)-y))
    yield "negative",profile(np.add.reduceat((norm(z-y)-norm(y))*(k<=0.),a)/total)
    yield "size",profile(relative(z))


def one(base,out,names,mode,seed,steps=8192,limit=48.):
    import gc,csv
    setup()
    dev=datasets(base)
    x=torch.as_tensor(dev[:,:355],device="cuda")
    d=G.source(base,mode=mode)
    print("Ready",mode,seed,d.shape,flush=True)
    pins=set()
    for name in names:
        target=out/f"{name}_{mode}_{seed}_{steps}.csv"
        if target.exists():continue
        net,meta,states=S.C.fit(lambda:factory(name,d),d,seed,limit=limit,fixed=steps,
                    lr=.00054,quantum=128,maximum=65536,device="cuda")
        print("training",name,meta["used"],meta["parameters"],meta["draw"],flush=True)
        pins.add(meta["draw"])
        assert len(pins)==1
        net.eval()
        entries=[]
        with torch.no_grad():
            for clock in ("fixed","time"):
                net.load_state_dict(states[clock])
                torch.cuda.synchronize()
                begin=time.monotonic()
                pred=torch.cat([S.predict(net,b)[0]for b in x.split(384)])
                torch.cuda.synchronize()
                elapsed=time.monotonic()-begin
                parts=list(metrics(dev,pred.cpu().numpy()))
                for label,vector in parts:
                    entries.append([name,mode,seed,meta["draw"],clock,*meta["used"][clock],
                                  meta["parameters"],elapsed,label,*vector])
                print("dev",name,mode,seed,clock,parts[0][1][-8:].round(5).tolist(),flush=True)
        with target.open("x",newline="")as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["name","mode","seed","draw","clock","steps","seconds","parameters",
                        "inference","metric",*LABELS,*FAMILIES,"mean"])
            w.writerows(entries)
        del net,states
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    import sys
    base,out=map(Path,sys.argv[1:3])
    out.mkdir(exist_ok=True,parents=True)
    one(base,out,sys.argv[5:],sys.argv[3],int(sys.argv[4]))
