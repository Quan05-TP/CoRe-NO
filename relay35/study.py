"""Common sampling, clock and checkpoint for H35 comparisons."""
import time,json
import numpy as np
import torch
from aperture32 import data as D,gaussian as G,nonlinear as N
from reach33 import innovation
from relay34 import study as S
from escape30 import budget
from resolve31 import learn
from frontier36 import bridge,branch,aperture,chart,flight
from . import source,path,losses,chain,martingale,gauge,jets,shell,robust,dispersion


SEEDS=(3509681,3509749,3509791)
PILOT=("Mirror","Flux","NoTurn","OneFace","Swap","Spin","NoTravel","NoTime","Linear",
       "Untied","Diagonal","Static","Motion","FluxFree","FluxSmall","Wider","FluxWide",
       "SymWide","LiftNative","Regress","Transport","March","DeepONet","Fourier")
OLD=("Regress","Transport","SymWide","LiftNative","March","DeepONet",
     "Fourier","PastWideDirect","Conv","Attention",
     "ControlWide","Anchor","DynamicCouple","Intense","Recurrent","Cross","SymMetric")
STEPS=8192
CAP=40.


def create(k,data):
    if k in flight.TYPES:return flight.Reader(k,data),flight.loss
    if k in chart.TYPES:return chart.Reader(k,data),chart.loss
    if k in aperture.TYPES:return aperture.Reader(k,data),aperture.loss
    if k in branch.TYPES:return branch.Reader(k,data),branch.loss
    if k in bridge.TYPES:return bridge.Reader(k,data),bridge.loss
    if k in dispersion.TYPES:return dispersion.Reader(k,data),dispersion.loss
    if k in robust.TYPES:return robust.Reader(k,data),robust.loss
    if k in shell.TYPES:return shell.Reader(k,data),shell.loss
    if k in jets.TYPES:return jets.Reader(k,data),jets.loss
    if k in gauge.TYPES:return gauge.Reader(k,data),gauge.loss
    if k in martingale.TYPES:return martingale.Reader(k,data),martingale.loss
    if k in chain.TYPES:return chain.Reader(k,data),losses.fit_loss
    if k in path.TYPES:
        return path.Reader(k,data),losses.fit_loss
    if k=="Regress":return N.Reader(k,data,D.FIXED),N.loss
    if k=="Transport":return innovation.Net(k,data),innovation.loss
    if k=="NoStatic":
        from continuum25 import trial
        return trial.create("Thermal1Now","Response.NoStatic",data)
    if k in OLD:return learn.model(k,data)
    raise ValueError(k)


def fit(k,bank,seed,steps=STEPS,batch=32,limit=CAP,lr=.00041,quantum=256):
    factory_loss=[]
    def factory():
        net,fn=create(k,bank)
        factory_loss.append(fn)
        return net
    def loss(p,y,q,net):
        return factory_loss[0](p,y,q,net)
    return budget.fit(factory,loss,bank,seed,fixed=steps,limit=limit,lr=lr,batch=batch,
                       quantum=quantum,maximum=steps*8)


def checks(args):
    rows=source.lists(args,"Check")
    labels,j,x,y,g=source.select(rows,768)
    a=list(source.released(args[2]))
    out=[("Historical",*row)for row in a]
    for n,k in enumerate(labels):
        ix=np.flatnonzero(j==n)
        out.append(("Simulator",k,(x[ix],y[ix]),g[ix]))
    return out


@torch.no_grad()
def assess(net,meta,states,examples,model,seed):
    x=np.concatenate([v for s,k,(v,y),g in examples])
    ptr=np.cumsum([0]+[len(g)for s,k,z,g in examples])
    rows=[]
    results={}
    for budget_label,state in states.items():
        net.load_state_dict(state,strict=True)
        start=time.monotonic()
        p=S.read(net,x)
        dur=time.monotonic()-start
        for i,(s,k,(v,y),g)in enumerate(examples):
            z=p[ptr[i]:ptr[i+1]]
            mu=z[:,D.I.CORE]
            truth=y[:,D.I.CORE]
            assert np.isfinite(mu).all() and mu.shape==truth.shape
            if s=="Historical":results[budget_label+k]=z
            clock=meta["used"][budget_label]
            rows.append(dict(model=model,seed=seed,split=s,panel=k,budget=budget_label,
                      steps=clock[0],seconds=clock[1],inference=dur,**G.stats(truth,mu)))
        t=rows[-len(examples):]
        def avg(prefix):
            return round(float(np.mean([v["skill"]for v in t if v["panel"].startswith(prefix)])),2)
        print("eval",model,budget_label,*[round(float(v["skill"]),2)for v in t if v["split"]=="Historical"],
              "sim",avg("Room"),avg("CrossH"),avg("CrossV"),flush=True)
    return rows,results


def training():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True


def run(args,dest,models=PILOT,seeds=SEEDS[:1],expanded=False,**kw):
    training()
    dest.mkdir(exist_ok=True,parents=True)
    mark=time.monotonic()
    if expanded:
        from . import regimes
        bank=regimes.make(*args)
    else:bank=source.make(*args)
    budget.sync("cuda")
    elapsed=time.monotonic()-mark
    ex=checks(args)
    if expanded:
        w=regimes.tests(args[0],'Check')
        ex.extend(('Simulator',k,(x[:768],y[:768]),g[:768])for k,(x,y),g in w)
    print("bank",[len(v)for v in bank],"prepare",round(elapsed,2),"panels",len(ex),flush=True)
    for seed in seeds:
        pin=set()
        for k in models:
            base=dest/(k+"_"+str(seed))
            log=base.with_suffix(".json")
            target=base.with_suffix(".csv")
            if target.is_file():
                pin.add(json.loads(log.read_bytes())["draw"])
                continue
            print("start",k,seed,flush=True)
            torch.cuda.reset_peak_memory_stats()
            net,meta,states=fit(k,bank,seed,**kw)
            meta.update(model=k,trainSize=[len(b)for b in bank],common=elapsed,
                        gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
            pin.add(meta["draw"])
            assert len(pin)==1
            rows,p=assess(net,meta,states,ex,k,seed)
            log.write_text(json.dumps(meta,indent=1)+"\n")
            torch.save(dict(states=states,meta=meta),base.with_suffix(".pt"))
            np.savez(base.with_suffix(".npz"),**p)
            G.save(target,rows)
            del net,states
            torch.cuda.empty_cache()
        assert len(pin)==1
