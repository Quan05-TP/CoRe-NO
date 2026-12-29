"""Measure update-matched and wall-clock-matched models on one optimizer path.

Timing starts before construction, per-model preprocessing and allocation.
All loss weights, Adam settings, EMA updates and mini-batch streams are
shared. Source generation is accounted separately. See the frozen protocol.
"""
from pathlib import Path
from hashlib import sha256
import torch
import time, json, os, gc, math

from .frames import split, risk, objective_pair
from .pilot import build

STEPS=16384
BATCH=128
SECONDS=135.
CHECK=64
RATES=(.00028,.00054,.00093)


def clock(device):
    if torch.device(device).type=="cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def configure():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False


def purge():
    from .propagation import all_laws
    from .continuation import prior
    from .frames import geometry
    all_laws.cache_clear()
    prior.cache_clear()
    geometry.cache_clear()
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()


def common_loss(model,batch,weight=.36):
    # All readers have the same target and can select the same loss.
    labels=batch[:,77:].reshape(-1,3,16)
    if hasattr(model,"fitted_components"):
        out,scale,conf,evaluated,extra=model.fitted_components(batch[:,:77],labels)
    else:
        out,scale,conf=model.estimate(batch[:,:77])
        evaluated,extra=out,0.
    y,p=objective_pair(labels,out,scale)
    if hasattr(model,"focus"):
        from .center import focused
        total=focused(y,p,model.focus,weight)+extra
    else:
        objective=risk(y,p)
        if weight:
            yt,pt=split(y)[1],split(p)[1]
            h=(yt.square().mean(-1)+.025).sqrt()
            spatial=risk(yt,pt)*(.5+.5/h)
            objective=(1.-weight)*objective+weight*spatial
        total=objective.mean()+extra
    if conf is not None:
        from .frames import bands
        from torch.nn import functional as F
        with torch.no_grad():
            y2=bands(labels/scale,model.public.unit)
            e2=bands(labels/scale-evaluated.detach(),model.public.unit)
            logerr=(e2+1.e-6).log().clamp(-12.,9.)
            advantage=((y2-e2)/(y2+e2+1.e-5)).clamp(-1.,1.)
        odds,gain,logvar=conf.unbind(-1)
        aux=(F.binary_cross_entropy_with_logits(odds,(e2<y2).float())+
             F.mse_loss(gain.tanh(),advantage)+.12*F.smooth_l1_loss(logvar,logerr))
        total=total+.024*aux
    return total


def snapshot(model):
    return {k:v.detach().clone()for k,v in model.state_dict().items()}


def digest(x):
    return sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def fit(kind,data,seed,lr=.00054,limit=SECONDS,steps=STEPS,batch=BATCH,
        check=CHECK,weight=.36,ema=True,graph=True,stream=None,factory=build,loss_fn=common_loss):
    device=data.device
    graph=graph and device.type=="cuda"
    if graph and stream is None:
        current=torch.cuda.current_stream()
        s=torch.cuda.Stream()
        s.wait_stream(current)
        with torch.cuda.stream(s):
            try:
                return fit(kind,data,seed,lr,limit,steps,batch,check,weight,ema,
                           graph,s,factory,loss_fn)
            finally:current.wait_stream(s)
    assert steps%check==0 and check>=16
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats()
    start=clock(device)
    torch.manual_seed(seed)
    net=factory(kind).to(device).train()
    init=clock(device)-start
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.013,betas=(.9,.98),
                          fused=graph,capturable=graph)
    rng=torch.Generator(device=device).manual_seed(seed*7+6)
    # The prefix has the same shape even if a faster model needs more draws.
    def sample():
        return torch.randint(len(data),(steps,batch),generator=rng,device=device)
    original=sample()
    order=original
    idx=torch.empty_like(order[0])
    states={k:snapshot(net)for k in ('fixed','time')}
    keys,live=zip(*net.named_parameters())
    avg=[a.detach().clone()for a in live]if ema else live
    setup=clock(device)-start
    def update():
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(net,data.index_select(0,idx),weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        return loss.detach()
    @torch.no_grad()
    def store(label):
        for k,v in zip(keys,avg):
            states[label][k].copy_(v)
    rows=[]
    used={}
    n=0
    while True:
        if n>0 and n%steps==0:order=sample()
        idx.copy_(order[n%steps])
        if graph and n>=12:
            if n==12:
                tape=torch.cuda.CUDAGraph()
                with torch.cuda.graph(tape,stream=stream):
                    value=update()
            tape.replay()
        else:value=update()
        n+=1
        if ema and n%16==0:
            with torch.no_grad():
                a=max(.016,16./n)
                torch._foreach_mul_(avg,1.-a)
                torch._foreach_add_(avg,list(live),alpha=a)
        if n%check:continue
        elapsed=clock(device)-start
        rows.append((n,elapsed))
        if elapsed<=limit:
            store('time')
            used['time']=[n,elapsed]
        if n==steps:
            store('fixed')
            used['fixed']=[n,elapsed]
        if n==check or n%8192==0 or (elapsed>limit and n>=steps):
            state=next(iter(opt.state.values()))["step"]
            val=float(value)
            if not math.isfinite(val) or int(state)!=n:
                raise ArithmeticError((kind,n,val,int(state)))
            print("fit",kind,n,round(elapsed,3),round(val,6),flush=True)
        if elapsed>limit and n>=steps:break
    if set(used)!={"time","fixed"}:raise ValueError(("setup exceeds budget",kind,setup))
    for snap in states.values():
        if not torch.stack([torch.isfinite(x).all()for x in snap.values()]).all():
            raise ArithmeticError(("nonfinite",kind))
    stats=dict(model=kind,seed=seed,batch=batch,lr=lr,init=init,setup=setup,ema=ema,
               used=used,limit=limit,steps=steps,draw=digest(original),check=check,weight=weight,
               peak_bytes=torch.cuda.max_memory_allocated()if device.type=="cuda"else None,
               seconds=clock(device)-start,parameters=sum(v.numel()for v in net.parameters()),
               history=rows,final_loss=float(value))
    return net.eval(),stats,states


def write_once(path,body):
    if path.exists():
        if path.read_bytes()!=body:raise FileExistsError(str(path))
        return
    tmp=path.with_suffix(path.suffix+'.tmp'+str(os.getpid()))
    with tmp.open('xb')as f:
        f.write(body)
    os.link(tmp,path)
    tmp.unlink()


def report(path,doc):
    write_once(path,(json.dumps(doc,sort_keys=True,allow_nan=False)+"\n").encode())
