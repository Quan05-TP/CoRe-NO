"""Single-device screens on prior releases and common simulator checks only."""
import csv,json,time
from pathlib import Path
import numpy as np
import torch
from aperture32 import data
from relay35 import study
from frontier36 import stream
from escape30 import budget
from resolve31 import learn
from . import development

BASE=("Inward","Conv","Chart","NoStatic","SymWide","March","TravelTrim","DeepONet","Fourier","Attention")
SEED=3801011
KEYS=("H31Devito","H31Overthrust","H31Mantle1","H31Mantle2","H28PIV",
      "H29RollH","H29RollV","H30Cube","H31Wave-Gauss","Room","Pulse","CrossH","CrossV")


def data_for_tests(args,history,n=320,extended=False):
    x,y,k=development.load(history)
    labels=k.astype("U40")
    labels[np.flatnonzero(k=="H29Roll").reshape(-1,4)[:,:2].ravel()]="H29RollH"
    labels[labels=="H29Roll"]="H29RollV"
    from relay35 import source,regimes
    from frontier36 import shear,exchange
    rows=list(source.synthetic(*args,"Check"))+list(regimes.tests(args[0],"Check"))
    rows.extend(shear.tests(args[0],"Check"))
    rows.extend(exchange.tests(args[0],"Check"))
    if extended:
        from . import echoes
        rows.extend(echoes.tests(batch=80))
    names,j,ex,ey,g=source.select(rows,n)
    # Keep every source stratum and every new historical panel.
    return np.concatenate([x,ex]),np.concatenate([y,ey]),np.r_[labels,np.array(names)[j]]


def create(name,bank):
    if name in ("Inward","DynamicNoLevel","DynamicSections","DynamicRateRef"):
        return learn.model(name,bank)
    from . import arch,cone,window
    if name in window.TYPES:return window.create(name,bank)
    if name in cone.TYPES:return cone.create(name,bank)
    if name in arch.TYPES:return arch.create(name,bank)
    return study.create(name,bank)


def fit(name,bank,seed,steps=8192,batch=32,limit=34.,lr=.00041,quantum=256):
    loss=[]
    def make():
        net,fn=create(name,bank)
        loss.append(fn)
        return net
    def objective(p,y,q,net):
        return loss[0](p,y,q,net)
    return budget.fit(make,objective,bank,seed,fixed=steps,limit=limit,
                    lr=lr,batch=batch,quantum=quantum,maximum=steps*10)


def measure(y,p,g):
    norm=lambda a:np.sqrt((a*a).mean(-1))
    a=norm(y)
    b=norm(p)
    e=norm(y-p)
    def mean(z):return float(z.mean())
    cos=np.divide((p*y).mean(1),a*b,out=np.zeros_like(a),where=a*b>0.).clip(-1.,1.)
    if a.mean()<=0.:raise ValueError("no motion")
    def skill(z):return (1.-mean(z)/mean(a))*100.
    return dict(n=len(a),hold=mean(a),error=mean(e),skill=skill(e),cosine=mean(cos),
        size=mean(b)/mean(a),win=mean(e<a),sign=mean(cos>0.),
        bestScale=skill(a*np.sqrt(1.-np.maximum(0.,cos)**2)),
        bestSigned=skill(a*np.sqrt(1.-cos**2)))


@torch.no_grad()
def report(net,states,example,meta,name,seed,dest,save):
    x,y,k=example
    net.eval()
    core=data.I.CORE
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    y=y[:,core].astype(float)
    preds={}
    rows=[]
    for b in ("fixed","time"):
        net.load_state_dict(states[b],strict=True)
        ans=study.S.read(net,x)[:,core]
        assert np.isfinite(ans).all()
        pr=ans.astype(float)
        if save:preds[b]=ans
        for panel in dict.fromkeys(k):
            mask=k==panel
            rows.append(dict(model=name,budget=b,seed=seed,panel=panel,steps=meta["used"][b][0],
                           seconds=meta["used"][b][1],**measure(y[mask],pr[mask],panel)))
        means=[round(np.mean([r["skill"]for r in rows if r["budget"]==b and
                             r["panel"].startswith(prefix)]),2) for prefix in KEYS]
        print(name,b,*means,flush=True)
    path=dest/(name+"_"+str(seed))
    if save:np.savez(path.with_suffix(".npz"),**preds)
    path.with_suffix(".json").write_text(json.dumps(meta,indent=1)+"\n")
    with path.with_suffix(".csv").open("w",newline="")as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(args,work,models=BASE,seed=SEED,folder="screen",save=True,modify=None,extended=False,**opts):
    study.training()
    dest=work/folder
    dest.mkdir(exist_ok=True)
    print("panels",*KEYS,flush=True)
    example=data_for_tests(args,work/"development.npz",extended=extended)
    print("checks",len(example[0]),flush=True)
    bank=stream.train(args)
    if modify:bank=modify(bank,work)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print("bank",list(map(len,bank)),torch.cuda.mem_get_info(),flush=True)
    pins=set()
    for name in models:
        path=dest/(name+"_"+str(seed))
        if path.with_suffix(".csv").exists():
            pins.add(json.loads(path.with_suffix(".json").read_bytes())["draw"])
            continue
        study.training()
        print("start",name,seed,flush=True)
        torch.cuda.reset_peak_memory_stats()
        net,meta,states=fit(name,bank,seed,**opts)
        pins.add(meta["draw"])
        assert len(pins)==1
        meta.update(gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),
                    model=name,training=list(map(len,bank)))
        report(net,states,example,meta,name,seed,dest,save)
        del net,states
        torch.cuda.empty_cache()
    assert len(pins)==1
