"""Price-fixed potential responses. Inputs are one packet at a time, no labels or panel features."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53.budget import configure,clock,purge
from reach53.aperture import design,make_packet
from reach53.horizon_forecast import references
from .ledger65 import (ar,table,save,thefile,split,locked,pilots,units,tag,
    REGISTER,SLOTS,TICKS,PRIMARY,MODEL,TRAINED,LINEAR,ORIGINAL_LINEAR,FORE,REF,BOUNDARY,WAVE,
    COUNTS,GAPS,PANELS,N)
from .match65 import get
from .geometry import correct
from .passage import states
from .subspace63 import Continue
from .select65 import CHANNELS,K,distance,potential,magnitude,step

BATCH=256
SPLIT=128


def inputs(home,p,g,reg):
    j=GAPS.index(g)
    pilot=pilots(home,p,reg)[:,j]
    d=ar.load(thefile(home/"extra65a",p),reg[p]["extra"])
    assert set(d)=={"v"} and d["v"].shape==(len(pilot),len(GAPS),N,48)
    optional=d["v"][:,j]
    qs,ss=zip(*(units(np.column_stack((pilot,optional[:,k])))for k in range(N)))
    values=np.stack([make_packet(q,k,g,np.ones(len(q)))for k,q in enumerate(qs)],1)
    return values,np.stack(ss,1)


def folder(home,slot,t,name):
    return home/FORE/t/str(slot)/name


def refpath(home,p,g,a):
    return home/FORE/"control"/tag(g,p)/(str(a)+".json")


def panels():
    return [(p,g,tag(g,p))for p in PANELS for g in GAPS]


def explain(z):
    """Pre-outcome diagnostics in packet units. These cannot enter the acquisition."""
    w,points=z["w"],z["atoms"]
    atoms=w[:,5:]
    signed=atoms[:,:K]+atoms[:,K:]
    speed=z["attributes"][:,:,4]*5.
    moving=signed*z["attributes"][:,:,0]
    mass=moving.sum(1)
    avg=(moving*speed).sum(1)/mass.clamp_min(1.e-20)
    std=(((speed-avg[:,None]).square()*moving).sum(1)/mass.clamp_min(1.e-20)).sqrt()
    point=z["estimate"]
    flat=torch.zeros_like(point)
    error=potential(points,w,point)
    signal=potential(points,w,flat)
    risk=error/signal.clamp_min(1.e-12)
    spread=potential(points,w,z["start"])
    contrast=magnitude(point)
    agree=contrast/signal.clamp_min(1.e-12)
    evidence=(z["external"]*signed).sum(1)
    rel=distance(z["median"],step(points,w,z["median"],1))
    audit=torch.stack([z["cover"],z["value"],z["gate"],w[:,0],spread,mass,
               w.square().sum(1),risk,avg,std,distance(z["start"],point),
               (magnitude(points[:,5:5+K])*moving).sum(1),contrast,agree,signal,
               error,evidence,rel],1)
    assert audit.shape==(len(w),len(CHANNELS))
    return audit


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
    for g in GAPS:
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
            z=references(values[:,k,:75],design(g)[k])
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
    assert len(hashes)==3888 and len(timing)==3840
    file=home/FORE/"latency.csv"
    table(file,timing)
    out=home/FORE/"sealed.json"
    ar.put(out,dict(split=REGISTER,lock=key,model=MODEL,entries=hashes,time=ar.stamp(file),
               analytic=refs,units=scales,diagnostics=CHANNELS))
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


if __name__=="__main__":
    job,i,root,key=sys.argv[1:]
    if job=="seal":seal(Path(root),key)
    elif job==REF:reference(Path(root),int(i),key)
    else:
        assert job==FORE
        apply(Path(root),int(i),key)
