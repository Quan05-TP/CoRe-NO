"""Sensor migration without access to held medium labels or calibration signals."""
from pathlib import Path
import csv,sys,time,math
import torch
from torch import nn
import numpy as np
from .registry import ar,save,table
from .report69 import archive
from .linear348 import load,resize,right,reduce,expand
from .net351 import UNet,Local,FNO,unpack,opt,metrics,settings
from .arrival356 import source_pair
from .migration357 import ROOT as CACHE
from .mesh303 import tick

ROOT="transfer358a"
LOCK="8c6332d03f526305b5a1a63eb6dc83f71414af193ccc035aef1395d3164d3cbb"
KEYS=("raw","stat","adjust","null","ref","gain")
NAMES=("Raw","Fixed","Scaled","Shuffle","Bank","Joint","Envelope","Neural","Fourier","RawFNO")
def inputs(home,held,split):
    assert split in ("train","dev")
    p=home/CACHE
    assert ar.stamp(p/"sealed.json")==LOCK
    assert ar.stamp(p/"ledger.csv")==ar.get(p/"sealed.json")["ledger"]
    with (p/"ledger.csv").open()as g:
        entries=list(csv.DictReader(g))
    fields={k:[]for k in KEYS}
    for m in source_pair(held):
        parts=sorted((r for r in entries if int(r["m"])==m and int(r["held"])==held and r["s"]==split),key=lambda r:int(r["start"]))
        assert len(parts)==(18 if split=="train"else 1)
        for i,r in enumerate(parts):
            f=p/r["path"]
            assert int(r["start"])==500*i and ar.stamp(f)==r["sha"]
            with np.load(f,allow_pickle=False)as z:
                for k in KEYS:fields[k].append(torch.from_numpy(z[k]).cuda())
    v={k:torch.cat(u)for k,u in fields.items()}
    v["truth"]=torch.cat([load(home,m,split,"y")for m in source_pair(held)])
    return v

def select(batch,ix):
    return {k:v[ix].float()for k,v in batch.items()}
def representation(block,k):
    # Exactly 64 feature channels, including the complete pressure history
    # in a space-to-depth reshape for every arm.
    raw=block["raw"]
    z=block["stat"]
    t=block["adjust"]
    b=block["ref"]
    j=block["null"]
    if k=="Raw":p=[raw]*3
    elif k=="Fixed":p=[z,z[:,:16]]
    elif k=="Scaled":p=[t,t[:,:16]]
    elif k=="Shuffle":p=[j]*3
    elif k=="Bank":p=[b,b[:,:16]]
    elif k=="Envelope":p=[z[:,16:],t[:,16:],z[:,16:]]
    elif k=="RawFNO":p=[raw]*3
    else:p=[z[:,:16],t[:,:16],(b[:,:16]+b[:,16:])*.5]
    return torch.cat([raw,*p],dim=1)
class Field(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.network=FNO(66)if kind in ("Fourier","RawFNO")else Local(66)if kind=="Neural"else UNet(66)
        t=torch.linspace(-1.,1.,64,device="cuda")
        self.register_buffer("grid",torch.stack(torch.meshgrid(t,t,indexing="ij"))[None])
    def forward(self,b):
        x=representation(b,self.kind)
        z=self.network(torch.cat([x,self.grid.expand(len(x),-1,-1,-1)],1))
        return unpack(z)

SEEDS=(1679,8421,503,871,3326,4152,8686,2611)
AXES=("updates","seconds")
BATCH=24
STEPS=4096
REVIEW=4
CAP=44.
BLOCK=8
MAX=32768
def lossfn(pred,y):
    # A common training objective. Relative squared error has a nonzero derivative at zero.
    return ((pred-y).square().sum(1)/y.square().sum(1).clamp_min(1.e-8)).mean()
def step(net,optimizer,d,ix):
    b=select(d,ix)
    optimizer.zero_grad(set_to_none=True)
    loss=lossfn(net(b),b["truth"])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
    optimizer.step()
@torch.no_grad()
def infer(net,v):
    return torch.cat([net(select(v,ix)).clamp(0.,1.) for ix in
                      torch.arange(len(v["raw"]),device="cuda").split(64)])

def run_fit(root,i,h,kind,tr,dev,order,fingerprint):
    seed=SEEDS[i]
    torch.manual_seed(409*seed+81)
    t=tick()
    net=Field(kind).cuda()
    par=sum(a.numel()for a in net.parameters())
    init={k:v.clone()for k,v in net.state_dict().items()}
    optimizer=opt(net,.001)
    for j in range(8):step(net,optimizer,tr,order[j])
    net.load_state_dict(init)
    optimizer=opt(net,.001)
    warm=tick()-t
    history=[[],[]]
    best=[None,None]
    elapsed=0.
    updates=0
    while min(map(len,history))<REVIEW:
        t=tick()
        for j in range(updates,updates+BLOCK):step(net,optimizer,tr,order[j])
        block=tick()-t
        updates+=BLOCK
        elapsed+=block
        assert updates<=MAX
        tests=[a for a,progress in enumerate((updates/STEPS,elapsed/CAP))
               if len(history[a])<REVIEW and progress*REVIEW>=len(history[a])+1.-1e-12]
        if not tests:continue
        start=tick()
        p=infer(net,dev)
        err=[metrics(q,v)[0]for q,v in zip(p.chunk(2),dev["truth"].chunk(2))]
        watch=tick()-start
        score=float(np.mean(err))
        assert math.isfinite(score)
        for a in tests:
            entry=dict(held=h,slot=i,seed=seed,method=kind,axis=AXES[a],review=len(history[a])+1,
                       step=updates,time=elapsed,mean=score,left=err[0],right=err[1],block=block,watch=watch)
            if best[a]is None or best[a][0]["mean"]>score:
                best[a]=entry,{k:v.clone()for k,v in net.state_dict().items()}
            history[a].append(entry)
    rows=[]
    for j,(q,w)in enumerate(best):
        name=f"w{i}_{h}_{kind}_{j}.npz"
        sha=save(root/name,**{k:v.cpu().numpy()for k,v in w.items()})
        last=history[j][-1]
        rows.append(dict(**q,setup=warm,updates=last["step"],seconds=last["time"],
                    reviews=len(history[j]),tail=last["block"],validate=sum(r["watch"]for r in history[j]),
                    params=par,name=name,weights=sha,order=fingerprint))
    return dict(weights=rows,history=sum(history,[]))

def check(root,i,h,k):
    d=ar.get(root/f"r{i}_{h}_{k}.json")
    assert len(d["weights"])==2 and len(d["history"])==2*REVIEW
    for a,r in enumerate(d["weights"]):
        assert (r["slot"],r["held"],r["method"],r["seed"],r["axis"])==(i,h,k,SEEDS[i],AXES[a])
        assert r["reviews"]==REVIEW and ar.stamp(root/r["name"])==r["weights"]
        assert r["mean"]==min(q["mean"]for q in d["history"]if q["axis"]==r["axis"])
        if a==0:assert r["updates"]==STEPS
        else:assert 0<=r["seconds"]-CAP<=r["tail"]+1.e-6
    return d
def run(root,home,i):
    t=time.perf_counter()
    settings()
    for h in range(3):
        if all((root/f"r{i}_{h}_{k}.json").is_file()for k in NAMES):
            for k in NAMES:check(root,i,h,k)
            continue
        tr,dev=(inputs(home,h,s)for s in ("train","dev"))
        gen=torch.Generator().manual_seed(SEEDS[i]*397+32)
        ids=torch.randint(18000,(MAX,BATCH),generator=gen)
        fingerprint=ar.sha(ids.numpy().tobytes())
        order=ids.cuda()
        print("loaded",i,h,round(tick()-t,1),torch.cuda.memory_allocated(),flush=True)
        for j in range(len(NAMES)):
            k=NAMES[(i+h+j)%len(NAMES)]
            path=root/f"r{i}_{h}_{k}.json"
            if path.exists():
                check(root,i,h,k)
                continue
            result=run_fit(root,i,h,k,tr,dev,order,fingerprint)
            ar.put(path,result)
            print("trained",i,h,k,round(tick()-t,1),*(round(q["mean"],4)for q in result["weights"]),flush=True)
        del tr,dev
    print("end",i,round(tick()-t,1),flush=True)

def summary(root,home):
    decisions=[];curves=[]
    for i in range(8):
        for h in range(3):
            items=[check(root,i,h,k)for k in NAMES]
            assert len({r["order"]for q in items for r in q["weights"]})==1
            for q in items:
                decisions+=q["weights"]
                curves+=q["history"]
    table(root/"budget.csv",decisions)
    table(root/"curve.csv",curves)
    rows=[]
    for h in range(3):
        for axis in AXES:
            for k in NAMES:
                part=[r for r in decisions if (r["held"],r["axis"],r["method"])==(h,axis,k)]
                assert len(part)==len(SEEDS)
                avg={f:float(np.mean([r[f]for r in part]))for f in ("mean","seconds","updates","left","right","params")}
                rows.append(dict(h=h,axis=axis,k=k,**avg))
    table(root/"dev.csv",rows)
    ar.put(root/"sealed.json",dict(input=LOCK,ledger=ar.stamp(root/"budget.csv"),names=NAMES,seeds=SEEDS,
                         axes=AXES,steps=STEPS,time=CAP,reviews=REVIEW))
    print("locked",ar.stamp(root/"sealed.json"))
    for k in NAMES:print(k,*[round(r["mean"],4)for r in rows if r["k"]==k])
    archive(home,root,["budget.csv","curve.csv","dev.csv","sealed.json"],"pack358_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
