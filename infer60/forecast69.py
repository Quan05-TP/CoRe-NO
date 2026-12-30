"""Price-fixed potential responses. Inputs are one packet at a time, no labels or panel features."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53.budget import configure,clock,purge
from reach53.aperture import design,make_packet
from reach53.horizon_forecast import references
from .ledger69 import (ar,table,save,thefile,split,locked,pilots,units,tag,
    REGISTER,SLOTS,TICKS,PRIMARY,MODEL,TRAINED,LINEAR,ORIGINAL_LINEAR,FORE,REF,BOUNDARY,WAVE,
    COUNTS,GAPS,PANELS,N,plans,edge,gaps,layout,GRID,HISTORY,history)
from .match68 import get
from .geometry import correct
from .passage import states
from .subspace63 import Continue
from .select68 import CHANNELS,explain

from . import support69 as ext,adapt68 as op

BATCH=256
SPLIT=128


def inputs(home,p,g,reg):
    k=tag(g,p)
    pilot=pilots(home,p,g,reg)
    d=ar.load(thefile(home/"extra69a",k),reg[k]["extra"])
    assert set(d)=={"v"} and d["v"].shape==(len(pilot),N,48)
    optional=d["v"]
    qs,ss=zip(*(units(np.column_stack((pilot,optional[:,k])))for k in range(N)))
    values=np.stack([make_packet(q,k,g,np.ones(len(q)))for k,q in enumerate(qs)],1)
    return values,np.stack(ss,1)


def folder(home,slot,t,name):
    return home/FORE/t/str(slot)/name


def refpath(home,p,g,a):
    return home/FORE/"control"/tag(g,p)/(str(a)+".json")


def panels():
    return [(p,g,tag(g,p))for p,g in plans()]


def runnet(model,packet):
    return torch.stack([torch.cat([model(b)for b in packet[:,k].contiguous().split(BATCH)])
                    for k in range(N)],1)


def diagnostic(model,packet,pred):
    responses=[]
    for k in range(N):
        features=[]
        for b,v in zip(packet[:,k].contiguous().split(BATCH),pred[:,k].split(BATCH)):
            z=model.path(b)
            r=z["dc"]+z["estimate"]*z["unit"]
            torch.testing.assert_close(v,r)
            features.append(explain(z))
        responses.append(torch.cat(features))
    return torch.stack(responses,1)


def variants(packet,pred,access,op):
    out=[]
    for k in range(N):
        xy=packet[:,k].contiguous().split(SPLIT)
        base=pred[:,k].contiguous().split(SPLIT)
        out.append(torch.cat([op(b[:,:75],v,access,k)for b,v in zip(xy,base)]))
    return torch.stack(out,1)


def corrections(packet,pred,access,wave):
    start=clock(packet.device)
    a=variants(packet,pred,access,lambda q,r,l,k:correct(q,r,*l[k])[0])
    t=clock(packet.device)
    b=variants(packet,pred,wave,lambda q,r,l,k:l.adjust(q,r,k)[0])
    end=clock(packet.device)
    assert a.size(2)==len(BOUNDARY) and b.size(2)==len(WAVE)
    return {k:z[:,:,j].cpu().numpy()for z,names in ((a,BOUNDARY),(b,WAVE))
                   for j,k in enumerate(names)},t-start,end-t

@torch.no_grad()
def apply(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    lock=locked(home,key)
    hashes=lock["orders"][str(slot)]["weights"]
    reg=split(home)
    batches={}
    scales={}
    for p,g,id_ in panels():
        x,s=inputs(home,p,g,reg)
        batches[id_]=torch.from_numpy(x).cuda()
        scales[id_]=ar.sha(s.tobytes())
    construction={}
    for g in (14,4):
        a=clock("cuda")
        early=[states(g,k,"cuda")for k in range(N)]
        b=clock("cuda")
        wave=Continue(g,"cuda")
        c=clock("cuda")
        construction[g]=(early,wave,b-a,c-b)
    ix=len(TRAINED)*slot//8
    seq=TRAINED[ix:]+TRAINED[:ix]
    for tick in TICKS[::1 if slot%2==0 else -1]:
        for name in seq:
            dst=folder(home,slot,tick,name)
            f=dst/"proof.json"
            stamp=hashes["read/both/"+name]
            meta=dict(slot=slot,clock=tick,name=name,weight=stamp,lock=key,units=scales)
            if not f.exists():
                purge()
                t=clock("cuda")
                net,weights=get(home,slot,name,tick)
                assert weights["file"]==stamp
                setup=clock("cuda")-t
                for _ in range(8):net(batches[tag(14,PANELS[0])][:BATCH,0].contiguous())
                files={}
                stats=[]
                for p,g,id_ in panels():
                    if callable(getattr(net,"geometry",None)):net.geometry(g,edge(p))
                    x=batches[id_]
                    t=clock("cuda")
                    y=runnet(net,x)
                    elapsed=clock("cuda")-t
                    assert tuple(y.shape)==(len(x),N,16) and torch.isfinite(y).all()
                    out={"pred":y.cpu().numpy()}
                    added=extra=probe=ap=wp=0.
                    if name==PRIMARY:
                        start=clock("cuda")
                        out["audit"]=diagnostic(net,x,y).cpu().numpy()
                        probe=clock("cuda")-start
                    if name=="Gradient":
                        early,wave,ap,wp=construction[g]
                        q,added,extra=corrections(x,y,early,wave)
                        out.update(q)
                    stats.append(dict(slot=slot,clock=tick,reader=name,panel=p,gap=g,n=len(x)*N,
                              batch=BATCH,seconds=elapsed,setup=setup,boundary=added,wave=extra,
                              setup_boundary=ap,setup_wave=wp,diagnostic=probe))
                    files[id_]=save(thefile(dst,id_),**out)
                ar.put(f,dict(meta,files=files,timing=stats))
                del net
            doc=ar.get(f)
            assert all(doc[k]==v for k,v in meta.items())
            print("complete",slot,tick,name,round(sum(r["seconds"]+r["wave"]+
                      r["boundary"]for r in doc["timing"]),2),flush=True)
    finalize_history(home,slot,key,lock,reg)
    print("end",slot,flush=True)


def reference(home,slot,key):
    configure()
    locked(home,key)
    reg=split(home)
    tasks=sorted([(p,g,k)for p,g,_ in panels()for k in range(N)],key=lambda x:-COUNTS[x[0]])
    bins=[[]for i in SLOTS]
    sizes=np.zeros(len(SLOTS),int)
    for p,g,k in tasks:
        j=sizes.argmin()
        bins[j].append((p,g,k))
        sizes[j]+=COUNTS[p]
    for p,g,k in bins[slot]:
        f=refpath(home,p,g,k)
        if not f.exists():
            values,scale=inputs(home,p,g,reg)
            start=time.monotonic()
            z=references(values[:,k,:75],layout(p,g)[k])
            seconds=time.monotonic()-start
            assert tuple(z)==ORIGINAL_LINEAR
            result={dst:z[src].astype("f")for src,dst in zip(ORIGINAL_LINEAR,LINEAR)}
            h=save(f.with_suffix(".npz"),**result)
            ar.put(f,dict(panel=p,gap=g,action=k,sha=h,lock=key,seconds=seconds,
                    n=len(values),units=ar.sha(scale.tobytes())))
        assert ar.get(f)["lock"]==key
        print("complete",slot,g,p,k,flush=True)
    print("end",slot,flush=True)


def seal(home,key):
    lock=locked(home,key)
    reg=split(home)
    refs=[]
    hashes={}
    timing=[]
    scales={}
    for p,g,id_ in panels():
        _,s=inputs(home,p,g,reg)
        scales[id_]=ar.sha(s.tobytes())
        for k in range(N):
            f=refpath(home,p,g,k)
            q=ar.get(f)
            assert (q["panel"],q["gap"],q["action"],q["lock"],q["units"])==(p,g,k,key,scales[id_])
            z=ar.load(f.with_suffix(".npz"),q["sha"])
            assert set(z)==set(LINEAR) and all(v.shape==(COUNTS[p],16)for v in z.values())
            hashes[f"ref/{id_}/{k}"]=q["sha"]
            refs.append(q)
    for slot in SLOTS:
        w=lock["orders"][str(slot)]["weights"]
        for tick in TICKS:
            for name in TRAINED:
                root=folder(home,slot,tick,name)
                d=ar.get(root/"proof.json")
                assert (d["slot"],d["clock"],d["name"],d["lock"])==(slot,tick,name,key)
                assert d["weight"]==w["read/both/"+name] and d["units"]==scales
                assert len(d["timing"])==len(panels())
                timing.extend(d["timing"])
                for p,g,id_ in panels():
                    h=ar.stamp(thefile(root,id_))
                    assert h==d["files"][id_]
                    hashes[f"{slot}/{tick}/{name}/{id_}"]=h
    assert len(hashes)==6960 and len(timing)==6912
    support,times=seal_history(home,key)
    timer=home/FORE/"adaptation.csv"
    table(timer,times)
    file=home/FORE/"latency.csv"
    table(file,timing)
    out=home/FORE/"sealed.json"
    ar.put(out,dict(split=REGISTER,lock=key,model=MODEL,entries=hashes,time=ar.stamp(file),
               analytic=refs,units=scales,diagnostics=CHANNELS,history=support,adapt=ar.stamp(timer)))
    print("sealed",ar.stamp(out),"entries",len(hashes),"latency",ar.stamp(file),flush=True)


def frames(home,p,g,slot,tick,doc):
    id_=tag(g,p)
    raw={}
    for k in range(N):
        f=refpath(home,p,g,k).with_suffix(".npz")
        for n,v in ar.load(f,doc["entries"][f"ref/{id_}/{k}"]).items():raw.setdefault(n,[]).append(v)
    pred={n:np.stack(v,1)for n,v in raw.items()}
    for name in TRAINED:
        f=thefile(folder(home,slot,tick,name),id_)
        data=ar.load(f,doc["entries"][f"{slot}/{tick}/{name}/{id_}"])
        pred[name]=data.pop("pred")
        if name==PRIMARY:audit=data.pop("audit")
        if name=="Gradient":
            for k in BOUNDARY+WAVE:pred[k]=data.pop(k)
        assert not data
    assert set(pred)==set(MODEL)
    assert audit.shape==(COUNTS[p],N,len(CHANNELS))
    assert all(v.shape==(COUNTS[p],N,16) for v in pred.values())
    return pred,audit


def historical(home,p,g,slot,tick):
    return thefile(home/FORE/"historical"/tick/str(slot),tag(g,p))


def prior_predictions(home,p,g,slot,tick,name,key):
    z=tag(g,p)
    if name in ext.CPU:
        parts=[]
        for k in range(N):
            f=refpath(home,p,g,k)
            start=time.monotonic()
            while not f.exists():
                if time.monotonic()-start>900:raise TimeoutError("waiting for analytical control")
                time.sleep(2.)
            q=ar.get(f)
            assert q["lock"]==key
            parts.append(ar.load(f.with_suffix(".npz"),q["sha"])[name])
        return np.stack(parts,1)
    dst=folder(home,slot,tick,name)
    doc=ar.get(dst/"proof.json")
    assert doc["lock"]==key
    return ar.load(thefile(dst,z),doc["files"][z])["pred"]


@torch.no_grad()
def transfer_batch(plan,x,y,q,anc,paid):
    """Each row is one isolated support set. No query-to-query operation."""
    tt=clock(x.device)
    bank=op.Bank(x,plan)
    end=clock(x.device)
    pred,extra=op.evaluate(bank,q,y,anc[PRIMARY],paid[PRIMARY])
    anchor=clock(x.device)
    # Offer the exact same residual transfer and simplex solver to the
    # competing anchors. Block-parallel operations share only input data.
    v=bank.query(q)
    keys=op.ANCHORS[1:]
    def unsqueeze(a):return torch.cat([a[k] for k in keys],-1)
    all_a=unsqueeze(anc)
    all_b=unsqueeze(paid)
    h0,b0=bank.use(y,v)
    hr,br=bank.use(y.repeat(1,1,len(keys))-all_a,v)
    def expanded(base,res,prior):
        n,m=prior.shape[:2]
        split=lambda a:a.unflatten(-1,(len(keys),16)).movedim(-2,1).flatten(0,1)
        return op.join(base.repeat_interleave(len(keys),0),split(res),split(prior))
    stack={k:expanded(h0[k],hr[k],all_a)for k in h0}
    coef,_=op.weights(stack,y.repeat_interleave(len(keys),0))
    guess=op.mix(coef,expanded(b0,br,all_b)).unflatten(0,(len(y),len(keys)))
    for i,k in enumerate(keys):pred["Guard"+k]=guess[:,i]
    # The screened fit is offered independently to all competitors.
    target=y.repeat_interleave(len(keys),0)
    average,_=op.weights(stack,target,robust=False)
    f={k:op.mix(average,v)for k,v in stack.items()}
    suggestion=op.mix(average,expanded(b0,br,all_b))
    aaa=all_a.unflatten(-1,(len(keys),16)).movedim(-2,1).flatten(0,1)
    bbb=all_b.unflatten(-1,(len(keys),16)).movedim(-2,1).flatten(0,1)
    tests=[v.repeat_interleave(len(keys),0)for v in op.shift(x,q)]
    guarded=op.apply_rule(f,target,aaa,bbb,suggestion,tests)[0][op.PRIMARY]
    for i,k in enumerate(keys):pred["Screen"+k]=guarded.unflatten(0,(len(y),len(keys)))[:,i]
    assert set(pred)==set(op.METHODS)
    finish=clock(x.device)
    return torch.stack([pred[k]for k in op.METHODS],2),extra,(end-tt,anchor-end,finish-anchor)


@torch.no_grad()
def rollout(plan,x,y,q,anc,paid,device="cuda",batch=64):
    pred=[]
    detail=[]
    timing=np.zeros(3)
    for a in range(0,len(x),batch):
        sl=slice(a,a+batch)
        def convert(z):return ext.tt(z[sl],device)
        wrap=lambda d:{k:convert(v)for k,v in d.items()}
        p,d,e=transfer_batch(plan,convert(x),convert(y),convert(q),wrap(anc),wrap(paid))
        pred.append(p)
        detail.append(d)
        timing+=np.array(e)
    return torch.cat(pred).cpu().numpy(),torch.cat(detail).cpu().numpy(),timing


def adapt(home,p,g,slot,tick,key,lock,reg):
    z=tag(g,p)
    dest=historical(home,p,g,slot,tick)
    doc=dest.with_suffix(".json")
    if doc.exists():
        assert ar.get(doc)["lock"]==key
        return
    x,y=history(home,p,g,reg)
    packet,scales=inputs(home,p,g,reg)
    frames=len(GRID[p][2])
    queries=(packet[:,:,:75].astype("d")*scales).reshape(-1,frames,N,75)
    anchors={}
    values={}
    entry=lock["orders"][str(slot)]["support"][tick]
    for k in op.ANCHORS:
        anchors[k]=ext.record(home,p,g,slot,tick,entry,k)
        pred=prior_predictions(home,p,g,slot,tick,k,key)
        values[k]=(pred*scales).reshape(-1,frames,N,16)
    assert len(x)==len(queries)==len(y)
    out=[]
    aux=[]
    timing=[]
    for a,plan in enumerate(layout(p,g)):
        view=lambda d:{k:v[:,:,a]for k,v in d.items()}
        u,v,stats=rollout(plan,x[:,:,a],y,queries[:,:,a],view(anchors),view(values))
        out.append(u)
        aux.append(v)
        timing.append(dict(panel=p,gap=g,slot=slot,clock=tick,action=a,sets=len(y),
             queries=len(y)*frames,setup=stats[0],primary_bank=stats[1],other_anchors=stats[2]))
    raw=np.stack(out,2).reshape(COUNTS[p],N,len(op.METHODS),16)
    gauge=np.stack(aux,2).reshape(COUNTS[p],N,len(ext.EXT_FIELDS))
    np.testing.assert_allclose(raw[:,:,op.METHODS.index("NoHistory")],values[PRIMARY].reshape(-1,N,16),
                               rtol=1.e-10,atol=1.e-10)
    # Keep restored units and float64. A packet with little change in the
    # exterior can still have finite, nonzero estimates from past data.
    sha=save(dest,raw=raw,diagnostic=gauge)
    ar.put(doc,dict(panel=p,gap=g,slot=slot,clock=tick,lock=key,sha=sha,methods=op.METHODS,rows=timing))


def finalize_history(home,slot,key,lock,reg):
    for tick in TICKS:
        for p,g in ext.HPLANS:
            adapt(home,p,g,slot,tick,key,lock,reg)
            print("adapted",slot,tick,p,g,flush=True)


def seal_history(home,key):
    out={}
    timing=[]
    for slot in SLOTS:
        for t in TICKS:
            for p,g in ext.HPLANS:
                f=historical(home,p,g,slot,t)
                doc=ar.get(f.with_suffix(".json"))
                assert (doc["panel"],doc["gap"],doc["slot"],doc["clock"])==(p,g,slot,t)
                assert doc["lock"]==key and tuple(doc["methods"])==op.METHODS
                assert doc["sha"]==ar.stamp(f)
                assert len(doc["rows"])==N
                out[f"{slot}/{t}/{tag(g,p)}"]=doc["sha"]
                timing.extend(doc["rows"])
    assert len(out)==128 and len(timing)==768
    return out,timing


def extended(home,p,g,slot,t,doc):
    f=historical(home,p,g,slot,t)
    data=ar.load(f,doc["history"][f"{slot}/{t}/{tag(g,p)}"])
    assert set(data)=={"raw","diagnostic"}
    assert data["raw"].shape==(COUNTS[p],N,len(op.METHODS),16)
    return data["raw"],data["diagnostic"]


if __name__=="__main__":
    job,i,root,key=sys.argv[1:]
    if job=="seal":seal(Path(root),key)
    elif job==REF:reference(Path(root),int(i),key)
    else:
        assert job==FORE
        apply(Path(root),int(i),key)
