"""Per-reader device and wall-clock accounting for paired development runs."""
import math,time,sys,json
import numpy as np
import torch
from pathlib import Path
from . import operator as op,readers,plans,source,paired,wide
from .source import norm,rms,read
from .probe import score
from . import laws

ARMS=("Path","NoCheck","NoValue","NoResidual","Pooled","Unaligned","MLP",
        "DeepONet","SHRED","Attention","FNO","UNet","AdaptiveLinear","Set")
TRANSFER=ARMS[:6]

def state(m):
    return {k:v.detach().clone()for k,v in m.state_dict().items()}

def elapsed(t):
    torch.cuda.synchronize()
    return time.monotonic()-t

def bundle(data,seed,arm):
    packs=[]
    for x,y in data:
        z,s=norm(x)
        packs.append((z,y/s,s))
    return tuple(torch.cat(v)for v in zip(*packs)),[len(a[0])for a in data]

def sample(chunks,n,gen):
    if n%len(chunks):raise ValueError("batch")
    return torch.cat([sum(chunks[:j])+torch.randint(k,(n//len(chunks),),generator=gen,device="cuda")
                        for j,k in enumerate(chunks)])

def forward(model,z):
    if isinstance(model,op.Transport):return model(z)[0]
    return model(z)

def evaluate(model,z,batch=512):
    return torch.cat([forward(model,x)for x in z.split(batch)])

def seedall(seed):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def train(model,fit,dev,seed,arm,cap=16.,batch=256,limit=12000,base=0.,formal=False,
          warm_lr=.0017,freeze=False,fixed_steps=512,objective=None,anneal=False):
    """One common optimization rule. Charge all work in this function.

    Validation and graph preparation are inside the clock. Checkpoint at
    the same early work counts, plus periodic late checks. Accept weights
    only if validation finishes before the deadline.
    """
    seedall(seed)
    elapsed(0.)
    begin=time.monotonic()
    (z,y,_),counts=bundle(fit,seed,arm)
    groups=[]
    for x,d in dev:
        a,s=norm(x)
        groups.append((a,d,s))
    g=torch.Generator(device="cuda").manual_seed(491+seed)
    p=[p for p in model.parameters()if p.requires_grad]
    opt=torch.optim.AdamW(p,lr=warm_lr,weight_decay=.001,fused=True)
    ids=torch.arange(batch,device="cuda")%len(z)
    def step():
        zz,yy=z.index_select(0,ids),y.index_select(0,ids)
        if objective is not None:
            loss=objective(model,zz,yy)
        elif isinstance(model,op.Transport):
            loss=op.loss(model,zz,yy)
        else:loss=op.objective(model(zz),yy)
        loss.backward()
        return loss
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        step()
    opt.zero_grad(set_to_none=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        loss=step()
    graph.replay()
    best=math.inf
    saved=None
    fixed=None
    beststep=-1
    steps=0
    record=[]
    block=16
    updates=0.
    events=[torch.cuda.Event(enable_timing=True)for _ in range(2)]

    @torch.no_grad()
    def check():
        nonlocal saved,beststep,best,fixed
        model.eval()
        values=[]
        for a,d,s in groups:
            v=evaluate(model,a)*s
            values.append(float(rms(v-d).mean()/rms(d).mean()))
        err=sum(values)/len(values)
        if not math.isfinite(err):raise FloatingPointError(arm)
        snap=state(model) if err<best or (formal and steps==fixed_steps) else None
        now=base+elapsed(begin)
        if now<=cap:
            record.append([steps,now,err,values])
            if err<best:
                best=err
                saved=snap
                beststep=steps
            if steps==fixed_steps:fixed=snap if formal else saved
        model.train()
        return now
    now=base+elapsed(begin)
    if isinstance(model,op.Transport) and not formal:now=check()
    last=now
    step_rate=.0005
    stop=cap-(.25 if formal else 0.)
    while now+step_rate*block<stop and steps<limit:
        if anneal and steps>=fixed_steps:
            # Use a warm-up plateau through the matched-work checkpoint.
            progress=max(0.,min(1.,(now-fixed_time)/max(.01,stop-fixed_time)))
            opt.param_groups[0]["lr"]=warm_lr*(.12+.88*.5*(1+math.cos(math.pi*progress)))
        events[0].record()
        draws=sample(counts,batch*block,g).view(len(counts),block,-1).transpose(0,1).reshape(block,batch)
        for idx in draws.unbind(0):
            ids.copy_(idx)
            graph.replay()
            opt.step()
        events[1].record()
        events[1].synchronize()
        dt=events[0].elapsed_time(events[1])*.001
        updates+=dt
        step_rate=dt/block
        if dt<=0 or not math.isfinite(float(loss)):
            raise FloatingPointError((arm,steps))
        steps+=block
        now=base+elapsed(begin)
        if formal:
            if steps in (64,256,fixed_steps,1024,2048,4096,8192,16384,32768,65536) or (steps>fixed_steps and now-last>=cap*.12):
                now=last=check()
            if steps==fixed_steps:fixed_time=now
        elif steps in (16,32,64,128,256,512,1024,2048,4096,8192) or (steps>512 and now-last>=cap*.13):
            now=last=check()
    if now<cap and (not record or steps!=record[-1][0]):check()
    if saved is None:raise ValueError(("no checkpoint",arm,cap,base,elapsed(begin)))
    model.load_state_dict(saved)
    model.eval()
    return dict(seed=seed,arm=arm,params=sum(t.numel()for t in p),prework=base,cap=cap,
        funding=base+elapsed(begin),updates=updates,steps=steps,chosen=beststep,
        checks=record,dev=best,batch=batch,fixed_steps=fixed_steps if fixed is not None else None,
        anneal=anneal,lr=warm_lr),saved,fixed


def take(data,index,limit=None):
    x,y=data
    if limit is not None:
        idx=torch.linspace(0,len(y)-1,min(limit,len(y)),device=x.device).round().long()
        return read(x.index_select(0,idx),index),y.index_select(0,idx)
    return read(x,index),y

def prepare(root,slot,layout,mode="both",held=True):
    wide_layout=layout in paired.NAMES
    loader=wide.load if wide_layout else source.load
    menu=paired if wide_layout else plans
    i=menu.NAMES.index(layout)
    plan=menu.PLANS[i]
    idx=torch.as_tensor(menu.INDEX[i],device="cuda")
    names=source.FAMILIES if mode=="both" else (mode,)
    fit=[take(loader(root,n,"fit"),idx)for n in names]
    dev=[take(loader(root,n,"dev"),idx,4096)for n in names]
    valid={n:take(loader(root,n,"cal"),idx,8192)for n in source.FAMILIES}
    if held:
        for n in ("oldRB","oldAcoustic","oldDev"):
            if n=="oldDev" and not (root/("wide"if wide_layout else "dev")/"oldDev.npz").exists(): continue
            x,y=take(loader(root,n,"cal"),idx)
            if torch.isfinite(x).all(): valid[n]=(x,y)
    return plan,fit,dev,valid

def diagnostics(m,valid):
    result={}
    with torch.no_grad():
        for k,(x,y)in valid.items():
            z,s=norm(x)
            p=evaluate(m,z)*s
            result[k]=score(p,y).cpu().tolist()
    return result

def run(root,slot,stage="try1"):
    torch.set_num_threads(1)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _run(root,slot,stage)

def _run(root,slot,stage):
    layout=("PlanEarly","PlateFast","FourComb","PlanComb",
            "LineFast","LineLong","Axialcomb","FourClose")[slot]
    if stage=="try2":
        layout=("Normal1Retarded","Thermal2Now","Thermal1Short","Compass2Now",
                "Thermal1Now","Normal2Retarded","Plates0","Edge1")[slot]
    if stage=="long":
        layout=("Thermal1Now","Thermal2Now","Edge1","PlanEarly")[slot%4]
    if stage in ("field","travel"):
        layout=("Thermal1Now","Thermal2Now","Edge1","PlanEarly",
                "LineEarly","FourComb","Normal2Retarded","Plates0")[slot]
    if stage in ("orbit","quotient"):
        layout=("Thermal1Now","Thermal2Now","Edge1","PlanEarly",
                "LineEarly","FourComb","PlateFast","Plates0")[slot]
    t0=time.monotonic()
    base=root/stage
    base.mkdir(exist_ok=True)
    print("warm",slot,torch.cuda.get_device_name(),flush=True)
    seed=1592+slot+(400 if stage=="try2" else 0)
    seedall(seed)
    plan,fit,dev,valid=prepare(root,slot,layout)
    print("loaded",layout,elapsed(t0),flush=True)
    # Select equal numbers per family from the fit fold for prototype fit.
    small=[]
    for x,y in fit:
        ii=torch.linspace(0,len(x)-1,110592,device=x.device).round().long()
        small.append((x[ii],y[ii]))
    begin=time.monotonic()
    lib=op.fit_library(small,plan,48,10,seed)
    priorcost=elapsed(begin)
    print("law",priorcost,flush=True)
    order=("Path","AdaptiveLinear","NoResidual","MLP","DeepONet","FNO","SHRED","UNet","Attention","Set","NoCheck","Unaligned","Pooled","NoValue")
    if stage=="try2":
        order=("Path","AdaptiveLinear","MLP","NoResidual","DeepONet","SHRED","FNO","NoCheck")
    if stage=="long":
        order=("Path","AdaptiveLinear","NoResidual","FNO")if slot<4 else ("MLP","DeepONet","SHRED","NoValue")
    if stage=="field":
        order=("Field","Lattice","Large","Shared")
    if stage=="travel":
        order=("Travel","Free","NoFlux","Geometry")
    if stage=="orbit":
        order=("Sym","Thermal","Twin","Dihedral","Eight","Unit")
    if stage=="quotient":
        order=("Phase","Plain","Full","FullPlain","Odd","OddGate","DualGate")
    for arm in order:
        seedall(seed)
        row=base/f"{layout}_{arm}.json"
        if row.exists():continue
        clock=time.monotonic()
        if stage=="field":
            from .fields import Lattice,Field
            m=(Field(plan,h=48 if arm=="Field"else 128) if arm in ("Field","Shared")else Lattice(plan,h=96 if arm=="Lattice"else 256)).cuda()
        elif stage=="travel":
            from .characteristic import Travel
            m=Travel(plan,arm).cuda()
        elif stage=="orbit":
            from .orbit import Orbit
            m=Orbit(plan,arm).cuda()
        elif stage=="quotient":
            from .quotient import Quotient
            m=Quotient(plan,arm).cuda()
        else:m=(op.Transport(lib,plan,arm)if arm in TRANSFER else readers.Competitor(arm,plan)).cuda()
        prior=diagnostics(m,valid)if arm=="Path"else {}
        cost=elapsed(clock)+(priorcost if arm in TRANSFER else 0)
        r,saved,fixed=train(m,fit,dev,seed,arm,cap=max({"try2":24.,"long":65.,"field":50.,"travel":46.,"orbit":48.,"quotient":47.}.get(stage,13.),cost+7.),base=cost,
                            batch=256,limit=200000 if stage in ("long","field","travel","orbit","quotient") else (40000 if stage=="try2" else 12000))
        r["diagnostics"]=diagnostics(m,valid)
        r["prior"]=prior
        row.write_text(json.dumps(r,allow_nan=False))
        if stage in ("try2","long","field","travel","orbit","quotient"):
            torch.save(dict(weights=saved,prior=lib if arm in TRANSFER else None),row.with_suffix(".pt"))
        print(layout,arm,r["steps"],r["chosen"],round(r["prework"],2),
              {k:round(v[0],3)for k,v in r["diagnostics"].items()},flush=True)
        del m
    print("DEVELOPMENT COMPLETE",slot,flush=True)

if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
