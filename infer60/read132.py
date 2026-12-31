"""Shared-budget estimator and mechanism interventions, with no target access."""
from pathlib import Path
import time,torch,sys
from . import train130 as tr,qp129 as decision,policy123 as old,evidence122 as ep
from . import review111 as m1,review113 as m3,review117 as m7,review118 as m8
from . import reader117 as features,prior119,apply110 as spec,common96 as c
from . import packet96 as d,isolate121 as support
from .registry import ar
from .design80 import ctr,rms
from reach53.budget import configure,clock

VERSIONS=(111,113,117,118)
MODULES=(m1,m3,m7,m8)
PIN={111:"ca8f86fefbc89558295900e708ee2253a4a93c6d1d2850ae72bfc1d21726eb06",
     113:"65cb77d175b47b063b3bbcc402fca7d1a38d3d6d8669a55bd5947781a873d878",117:tr.KEY117}
LABELS=tr.SHARED+tr.EXTRA
RAW=tuple(s for m in MODULES for s in tuple(m.d.ARMS)+m.ALT)
PROBES=("ReverseTest117","EvenTest117","ShiftTest117","FreeTest117","StaticTest117","BlendTest117")
MOVIE=("LawPacket","LawInitial","LawFlip","LawFrozen","LawFixed")
MAIN="Q130_"+tr.BASE
NAMES=tuple("Full_"+x for x in RAW)+("Frozen_H53",)+tuple("Q130_"+k for k in LABELS)+tuple(
    "Decision_"+k for k in decision.OPTIONS[1:])+tuple("Change_"+k for k in PROBES+MOVIE)
DIAG=decision.INFO+("scale","actual_size")
assert len(RAW)==36 and len(NAMES)==len(set(NAMES))==84
assert len(LABELS)==20


def keys(home):
    out={v:ar.stamp(home/m.tune.SELECTION/"weights.json")for v,m in zip(VERSIONS,MODULES)}
    assert all(out[k]==v for k,v in PIN.items())
    return out


def banks(home,i,clk,locks,device):
    result={}
    for v,m in zip(VERSIONS,MODULES):
        bank=m.tune.models(home,i,clk,locks[v],device)
        assert set(bank)==set(m.d.ARMS)
        result[v]={s:bank[s]for s in m.d.ARMS}
    return result


def prepare(net,h,q,g):
    raw,scale=features.prepare(h,q,g,net)
    prior=prior119.predict(net,h,q,g)
    return raw,scale,prior


def forecast(models,raw,scale):
    out=[]
    for k,m in zip(VERSIONS,MODULES):
        x=raw if k in (117,118)else raw[...,:features.base.F].contiguous()
        ans=m.runset(models[k],x,scale)
        assert ans.size(2)==len(models[k])+len(m.ALT)
        out.append(ans)
    return ctr(torch.cat(out,2))


def load(home,key,i,clk):
    root=home/tr.SELECTION
    assert ar.stamp(root/"weights.json")==key
    seal=ar.get(root/"weights.json")
    return {k:tr.load(root,seal["models"],k,clk,i)for k in LABELS}


def evidence(shared,prior,g):
    lin,aux,ext,views=shared
    x,f,fd,t,p,hint=c.restore(aux)
    records={}
    for label,mode,col in (("std","free",0),("LawPacket","free",1),
              ("LawInitial","free",2),("LawFlip","free",4),
              ("LawFrozen","frozen",0),("LawFixed","base",0)):
        records[label]=ep.evidence(x,g,lin["legacy"],f,t,ext["kernel"],ext["details"],
                                   prior,views[mode],law=col)
    return records


def adapt(models,records,net,prior):
    n,t=net.shape[:2]
    data=records["std"]
    all0={name:u for name,u in zip(RAW,net.unbind(2))}
    all0["H53"]=prior[:,20:]
    all0[None]=torch.zeros_like(all0["H53"])
    parts=[]
    def apply(label,read,record="std",report=False):
        model=models[label]
        feat=tr.pack(old.join(records[record],all0[read]),label)
        if report:
            a,b=decision.variants(model,feat)
            return a.unflatten(0,(n,t)),b.unflatten(0,(n,t))
        return model(feat).unflatten(0,(n,t))
    for label in LABELS:
        name=tr.spec(label)[0]
        if label==tr.BASE:
            z,w=apply(label,name,report=True)
            parts.append(z[:,:,0])
        else:parts.append(apply(label,name))
    parts.extend(z[:,:,1:].unbind(2))
    parts.extend(apply(tr.BASE,name)for name in PROBES)
    parts.extend(apply(tr.BASE,tr.BASE,record=label)for label in MOVIE)
    scale=data["scale"].double()
    ans=ctr(torch.stack(parts,2).double())*scale[...,None,None]
    full=torch.cat((net,prior[:,20:,None],ans),2)
    gate=full[:,:,NAMES.index("Decision_GateOff")]
    primary=full[:,:,NAMES.index(MAIN)]
    diag=torch.cat((w.double(),scale[...,None],rms(primary-gate)[...,None]),2)
    assert full.shape==(n,t,len(NAMES),16) and diag.shape==(n,t,len(DIAG))
    assert full.isfinite().all() and diag.isfinite().all()
    return full,diag


def shared(home,row):
    group,tag,g,n,t,sha=row
    def read(role):
        f=d.path(home/spec.ROOT,group,tag,role)
        return c.as_torch(d.load(f,spec.LOCK,sha)[1],"cpu")
    lin,aux,ext=map(read,("linear","common","exterior"))
    views={}
    for stage in ("free","base","frozen"):
        layer=read(stage)
        views[stage]=support.license(layer["z"],layer["v"],layer["length"],aux["unit"][:,20:],g)
    return lin,aux,ext,views


@torch.no_grad()
def source(home,i,weights):
    spec.configure()
    device="cuda"
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    configure()
    book=keys(home)
    assert weights==book[118]
    net=features.anchor.anchor(home,i,device)
    models={k:banks(home,i,k,book,device)for k in d.CLOCKS}
    start=time.time()
    for row in d.plans(home):
        group,tag,g,n,t,sha=row
        h,q=d.read(home,spec.LOCK,row,device)
        mark=clock(device)
        raw,scale,prior=prepare(net,h,q,g)
        cost=clock(device)-mark
        for clk,bank in models.items():
            dest=d.path(home/spec.ROOT,group,tag,"full",i,clk)
            if d.done(dest,spec.LOCK,sha):continue
            mark=clock(device)
            answer=forecast(bank,raw,scale)
            seconds=clock(device)-mark
            d.write(dest,spec.LOCK,sha,dict(pred=answer,anchor=prior),slot=i,clock=clk,
                 names=RAW,weights=book,setup=cost if clk==d.CLOCKS[0]else 0.,seconds=seconds)
        print("full",tag,i,round(time.time()-start,2),flush=True)
    print("end full",i,flush=True)


@torch.no_grad()
def combine(home,i,key):
    spec.configure()
    torch.set_num_threads(1)
    models={k:load(home,key,i,k)for k in d.CLOCKS}
    book={str(k):v for k,v in keys(home).items()}
    start=time.time()
    for row in d.plans(home):
        group,tag,g,n,t,sha=row
        tick=time.monotonic()
        base=shared(home,row)
        offset=base[0]["level"][...,c.LEVEL,None,None]
        records=None
        for clk in d.CLOCKS:
            dest=d.path(home/spec.ROOT,group,tag,"new",i,clk)
            if d.done(dest,spec.LOCK,sha):continue
            f=d.path(home/spec.ROOT,group,tag,"full",i,clk)
            note,content=d.load(f,spec.LOCK,sha)
            assert note["weights"]==book and tuple(note["names"])==RAW
            assert (note["clock"],note["slot"])==(clk,i)
            new=c.as_torch(content,"cpu")
            if records is None:
                prior=new["anchor"]
                records=evidence(base,prior,g)
                setup=time.monotonic()-tick
            else:
                assert torch.equal(prior,new["anchor"])
                setup=0.
            mark=time.monotonic()
            full,diag=adapt(models[clk],records,new["pred"],prior)
            seconds=time.monotonic()-mark
            d.write(dest,spec.LOCK,sha,dict(pred=full+offset,diagnostic=diag),
                    slot=i,clock=clk,model=key,names=NAMES,details=DIAG,seconds=seconds,setup=setup)
        print("combined",tag,i,round(time.time()-start,2),flush=True)
    print("end combine",i,flush=True)


if __name__=="__main__":
    role,path,i,key=sys.argv[1:]
    {"full":source,"new":combine}[role](Path(path),int(i),key)
