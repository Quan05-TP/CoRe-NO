"""H268. Locked predictions and trajectory-wise calibration for each fitted rule.

No public evaluations. A single request receives its own radius. The
calibration score takes a max over both requests from a trajectory.
"""
from pathlib import Path
import sys,torch,numpy as np,math
from . import budget264 as b,network265 as ref,budget265 as r,compare266 as m
from . import bank267 as sym,features261 as f,model262 as net
from .registry import ar,table,save,SLOTS
from .report69 import archive
from . import report150 as rep
LOCK={b.STAGE:"d9f4a49b07e226fa8d1803b191916f89a2672d0b7c32c0917ceb41ac68978eb2",r.STAGE:"ed35540dd80a73e114b74d79a4fa169c8b5fa8f5fa04b3a7cead89ab178dd912",
      m.STAGE:"75546d4cf12e4bb45a387af05c5b8f602cafd5bb09aa385b268e30ee1a5755a0",sym.STAGE:"71e3255e29148ae90f0757c116490c90fd43307ce5ebd78dd5743c6e5f5348ed",f.STAGE:b.LOCK}
STAGE="pred268a"
CLOCKS=b.CLOCKS
TESTS=("Simulation",*m.d.PARTS)
PRIMARY="Modes"
MODELS=(*b.METHODS,*r.METHODS)
RISK=.10
PROFILES=("residual","exterior","history","spread","signal","constant")
REMOVE=("phase","lift","delay","proxy","joint","analytic","kernel","spectral")
ABLATIONS=tuple("Drop"+k for k in REMOVE)+("NoRaw","NoGlobal","NoLocal","Tied","Flat","Opposite")
NAMES=(*MODELS,*ABLATIONS)


def file(root,k,i,clk):return root/f"{k}_{i}_{clk}.npz"


def inputs(home,k,docs):
    if k in ("Calibration","Simulation","Validation"):
        ids={"Calibration":range(26,29),"Simulation":range(29,32),"Validation":range(24,26)}[k]
        return net.frames(home,ids,doc=docs[f.STAGE])
    return m.features(home,k,docs[f.STAGE])


def models(home,docs,clk,i):
    nets={}
    for mod in b,r:
        for name in mod.METHODS:nets[name]=mod.load(home/mod.STAGE,i,clk,name,docs[mod.STAGE])
    return nets


def risk(data,pred,dev):
    x=data["scale"][:,None]
    shape=pred.norm(dim=-1)
    def ext(v):return v.expand_as(shape)
    y=data["z"].double()
    center=y.mean(1,True)
    spread=(y-center).square().sum(2).mean(1,True).sqrt()*x
    early=data["coef"].double().norm(dim=1,keepdim=True)*x
    return torch.stack((dev,ext(x),ext(early),ext(spread),shape,torch.ones_like(shape)),2).clamp_min(1.e-13)


def calibrate(data,pred,dev):
    radius=risk(data,pred,dev)
    scale=(data["y"][:,None]-pred).norm(dim=-1)
    value=(scale[...,None]/radius).unflatten(0,(-1,2)).amax(1)
    # Per-simulator quantile at ceil((n+1)*(1-alpha)).
    sets=value.unflatten(0,(8,-1))
    def profile(y):
        q=math.ceil((len(y)+1)*(1.-RISK))
        return y.kthvalue(q,dim=0).values
    curves=torch.stack([profile(y)for y in sets])
    quant=torch.stack((profile(value),curves.amax(0)))
    coverage=(value[None]<=quant[:,None]).double().mean(1)
    assert torch.isfinite(quant).all()and coverage.min()>=.90
    return quant,coverage,curves


def remove(net0,src):
    x,g,r,m,z,coef=src
    out={}
    for typ in REMOVE:
        good=m.clone()
        ids=[j for j,k in enumerate(f.NAMES)if k.startswith(typ+"_")and j!=f.M-1]
        assert len(ids)
        good[:,ids]=False
        out["Drop"+typ]=net.infer(net0,(x,g,r,good,z,coef),PRIMARY)[0]
    for name,idx in zip(("NoRaw","NoGlobal","NoLocal"),(2,1,0)):
        many=list(src)
        many[idx]=torch.zeros_like(many[idx])
        out[name]=net.infer(net0,many,PRIMARY)[0]
    v,_,w=net.infer(net0,src,PRIMARY)
    out["Tied"]=(w.mean(2,True)*z).sum(1)
    out["Flat"]=(z*m[...,None]).sum(1)/m.sum(1,True)
    out["Opposite"]=-v
    assert tuple(out)==ABLATIONS
    return torch.stack(tuple(out.values()),1)


def estimate(data,norm,nets,probe=False):
    src=net.convert(data,norm)
    direct=ref.convert(data,norm)
    records=[]
    dev=[]
    costs=[]
    for key in MODELS:
        start=m.timed()
        if key in b.METHODS:
            pred,rad,_=net.infer(nets[key],src,key)
        else:
            pred=ref.infer(nets[key],direct)
            rad=data["coef"].norm(dim=-1)
        costs.append(m.timed()-start)
        records.append(pred)
        dev.append(rad)
    unit=data["scale"][:,None]
    pred=torch.stack(records,1).double()*unit[...,None]
    radius=torch.stack(dev,1).double()*unit
    assert torch.isfinite(pred).all()and torch.isfinite(radius).all()
    if probe:
        more=remove(nets[PRIMARY],src)
        pred=torch.cat((pred,more.double()*unit[...,None]),1)
    return pred,radius,costs


def records(i,clk,factor,coverage,curves):
    labels=("pool","maximum",*f.a.data.GROUPS)
    for k,s in enumerate(torch.cat([factor,curves])):
        for j,name in enumerate(MODELS):
            for p,profile in enumerate(PROFILES):
                yield dict(slot=i,clock=clk,method=name,profile=profile,law=labels[k],
                     factor=float(s[j,p]),coverage=(float(coverage[k,j,p])if k<2 else ""))


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    m.d.b.timecheck()
    docs={k:m.load(home/k,v)for k,v in LOCK.items()}
    for k in b,r:assert docs[k.STAGE]["input"]==b.LOCK
    norm=b.normread(home/b.STAGE,docs[b.STAGE])
    also=r.normread(home/r.STAGE,docs[r.STAGE])
    for key in norm:
        for x,y in zip(norm[key],also[key]):assert torch.equal(x,y)
    cal=inputs(home,"Calibration",docs)
    cfg={}
    report=[]
    for clk in CLOCKS:
        nets=models(home,docs,clk,i)
        pred,dev,_=estimate(cal,norm,nets)
        factor,coverage,curves=calibrate(cal,pred,dev)
        report.extend(records(i,clk,factor.cpu(),coverage.cpu(),curves.cpu()))
        cfg[clk]=nets,factor
        print("cal",i,clk,factor[:,2,0].tolist(),flush=True)
    if not (root/f"cal{i}.csv").exists():table(root/f"cal{i}.csv",report)
    for j,k in enumerate(TESTS[i:]+TESTS[:i]):
        data=inputs(home,k,docs)
        for clk in CLOCKS:
            fn=file(root,k,i,clk)
            tag=fn.with_suffix(".json")
            if tag.is_file():
                assert ar.get(tag)["sha"]==ar.stamp(fn)
                continue
            nets,factor=cfg[clk]
            pred,rad,cost=estimate(data,norm,nets,True)
            radius=risk(data,pred[:,:len(MODELS)],rad)
            assert torch.isfinite(pred).all()and pred.shape[1:]==(len(NAMES),15)
            err=0.
            if j in (0,1,7,12,33,42):
                # Swap requests and reverse trajectory order inside equal batches.
                n=min(128,len(pred))
                sub={name:v[:n].flip(0)for name,v in data.items()}
                alt,_,_=estimate(sub,norm,nets,True)
                err=float(((alt.flip(0)-pred[:n]).abs()/(1.+pred[:n].abs())).max())
                assert err<.0001,err
            sha=save(fn,coef=pred.cpu().numpy(),radius=radius.cpu().numpy(),factor=factor.cpu().numpy())
            ar.put(tag,dict(sha=sha,slot=i,clock=clk,panel=k,locks=LOCK,rows=len(pred),error=err,times=cost))
        print("done",i,k,len(pred),err,flush=True)
    print("end",i,flush=True)


def seal(root,home):
    files={}
    timing=[]
    cal=[]
    for i in SLOTS:
        cal+=rep.read(root/f"cal{i}.csv")
        for k in TESTS:
            for clk in CLOCKS:
                fn=file(root,k,i,clk)
                tag=fn.with_suffix(".json")
                a=ar.get(tag)
                assert (a["slot"],a["clock"],a["panel"],a["locks"])==(i,clk,k,LOCK)
                assert a["rows"]==(3072 if k=="Simulation"else 2*m.d.data.counts(k))
                assert ar.stamp(fn)==a["sha"]
                files[fn.name]=dict(sha=a["sha"],metadata=ar.stamp(tag))
                timing.append(dict(slot=i,clock=clk,panel=k,rows=a["rows"],reversal=a["error"],**dict(zip(MODELS,a["times"]))))
    table(root/"timing.csv",timing)
    table(root/"calibration.csv",cal)
    assert len(cal)==16*len(MODELS)*len(PROFILES)*10
    ar.put(root/"sealed.json",dict(locks=LOCK,names=NAMES,trained=MODELS,files=files,primary=PRIMARY,profiles=PROFILES,
           timing=ar.stamp(root/"timing.csv"),calibration=ar.stamp(root/"calibration.csv")))
    print("locked",ar.stamp(root/"sealed.json"),len(files),max(x["reversal"]for x in timing))
    archive(home,root,["sealed.json","timing.csv","calibration.csv"],"pack268_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
