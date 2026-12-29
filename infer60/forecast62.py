"""Release two. The only inputs to a reader are 75 paid values and layout."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53.budget import configure,clock,purge,digest
from reach53.horizon_forecast import references
from reach53.aperture import design,make_packet
from .ledger62 import (split,locked,REGISTER,COUNTS,TRAINED,FORE,MODEL,PRIMARY,GAP,CTRL,SOLVER,
           ARMS,RESOLVE,TICKS,SLOTS,LINEAR,PANELS,ar,table,thefile,save,pilot,units,weights)
from .train62 import load
from .fit import load as old
from .geometry import correct,NEW
from .passage import states
from .ambiguity_policy import N
from .innovation import SPECS
from .atlas62 import cos
from .reduce import center,norm

CHUNK=128
FIELDS=("weight_peak","weight_effective","discard","exterior_error","best_error",
        "uniform_error","step","spread","nonlinear","direction","duty_low","duty_high",
        "predicted_gain","mean_sign","mean_direction")


def inputs(home,p,reg):
    x=pilot(home,p,reg)
    a=ar.load(thefile(home/"extra62a",p),reg[p]["extra"])
    assert set(a)=={"v"} and a["v"].shape==(COUNTS[p],6,48)
    q,s=zip(*(units(np.column_stack([x,a["v"][:,k]]))for k in range(6)))
    packets=np.stack([make_packet(q[k],k,GAP,np.ones(len(x)))for k in range(6)],1)
    return packets,np.stack(s,1)


def reader(home,slot,t,name):
    if name in ARMS:return load(home,slot,name,t)
    return old(home/(SOLVER if name in RESOLVE else CTRL),slot,name,t)


def auxiliary(q):
    w=q["weight"].mean(2)
    residual=q["heldout"].clamp_min(0.).sqrt()
    pick=(w*residual).sum(1,True)
    hold=q["field"]/q["unit"]
    def cosine(x,y):return cos(x,y)
    features=torch.cat([w.amax(1,True),w.square().sum(1,True).reciprocal(),
        q["plan"][:,:,-1].mean(1,True),pick,residual.amin(1,True),residual.mean(1,True),
        q["departure"],q["uncertainty"],norm(q["modal"]-hold)[:,None],
        cosine(q["modal"],hold),q["plan"][:,0,1:2],q["plan"][:,-1,1:2],
        q["advantage"][:,:1],-q["advantage"][:,2:],cosine(q["response"],hold)],1)
    assert features.shape==(len(w),len(FIELDS))
    return features


def folder(home,slot,t,name):
    return home/FORE/t/str(slot)/name


def hashes(home,slot,lock):
    rows,_=weights(home,slot)
    existing={r["method"]:r["sha"]for r in rows if r["stage"]=="read"}
    assert existing==lock["trained"][str(slot)]
    return existing


@torch.no_grad()
def apply(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    lock=locked(home,key)
    reg=split(home)
    existing=hashes(home,slot,lock)
    batches={}
    units_sha={}
    for p in PANELS:
        x,s=inputs(home,p,reg)
        units_sha[p]=ar.sha(s.tobytes())
        batches[p]=torch.from_numpy(x).cuda()
    setup=clock("cuda")
    banks=[states(GAP,k,"cuda")for k in range(N)]
    extra_setup=clock("cuda")-setup
    seq=list(TRAINED)
    offset=len(seq)*slot//8
    seq=seq[offset:]+seq[:offset]
    for tick in TICKS[::1 if slot%2==0 else -1]:
        for name in seq:
            dst=folder(home,slot,tick,name)
            path=dst/"proof.json"
            meta=dict(slot=slot,clock=tick,name=name,weight=existing[name],lock=key,units=units_sha)
            if not path.exists():
                purge()
                before=clock("cuda")
                net,record=reader(home,slot,tick,name)
                assert record["file"]==existing[name]
                construction=clock("cuda")-before
                for _ in range(8):net(batches[PANELS[0]][:CHUNK,0].contiguous())
                files={}
                times=[]
                for p in PANELS:
                    packet=batches[p]
                    start=clock("cuda")
                    pred=torch.stack([torch.cat([net(b)for b in packet[:,j].contiguous().split(CHUNK)])
                                     for j in range(N)],1)
                    seconds=clock("cuda")-start
                    assert pred.shape==(COUNTS[p],6,16) and torch.isfinite(pred).all()
                    out=dict(pred=pred.cpu().numpy())
                    extra=0.
                    if name=="Gradient":
                        start=clock("cuda")
                        results=[]
                        for j in range(N):
                            blocks=packet[:,j].contiguous().split(CHUNK)
                            base=pred[:,j].contiguous().split(CHUNK)
                            results.append(torch.cat([correct(b[:,:75],f,*banks[j])[0]
                                                 for b,f in zip(blocks,base)]))
                        corr=torch.stack(results,1)
                        extra=clock("cuda")-start
                        out.update({k:corr[:,:,i].cpu().numpy()for i,k in enumerate(NEW)})
                    if name==PRIMARY:
                        features=[]
                        for j in range(N):
                            notes=[]
                            for b in packet[:,j].contiguous().split(CHUNK):
                                q=net.path(b)
                                notes.append(torch.cat((auxiliary(q),q["field"]/q["unit"],
                                      q["modal"],q["unit"]),1))
                            features.append(torch.cat(notes))
                        out["audit"]=torch.stack(features,1).cpu().numpy()
                    files[p]=save(thefile(dst,p),**out)
                    times.append(dict(slot=slot,clock=tick,reader=name,panel=p,n=len(packet)*N,
                              seconds=seconds,added=extra,setup=construction,
                              extra_setup=extra_setup if name=="Gradient"else 0.))
                ar.put(path,dict(meta,files=files,timing=times))
                del net
            d=ar.get(path)
            assert all(d[k]==v for k,v in meta.items())
            print("complete",slot,tick,name,round(sum(r["seconds"]+r["added"]for r in d["timing"]),3),
                  flush=True)
    print("end",slot,flush=True)


def reference(home,slot,key):
    configure()
    locked(home,key)
    reg=split(home)
    tasks=sorted(((p,a)for p in PANELS for a in range(N)),key=lambda w:-COUNTS[w[0]])
    assigned=[[]for _ in SLOTS]
    jobs=np.zeros(8,int)
    for p,a in tasks:
        j=int(jobs.argmin())
        assigned[j].append((p,a))
        jobs[j]+=COUNTS[p]
    for p,a in assigned[slot]:
        f=home/FORE/"analytic"/p/f"{a}.json"
        if not f.exists():
            x,s=inputs(home,p,reg)
            start=time.monotonic()
            out=references(x[:,a,:75],design(GAP)[a])
            elapsed=time.monotonic()-start
            assert tuple(out)==LINEAR
            h=save(f.with_suffix(".npz"),**{k:v.astype("f")for k,v in out.items()})
            ar.put(f,dict(panel=p,action=a,sha=h,lock=key,seconds=elapsed,units=ar.sha(s.tobytes())))
        assert ar.get(f)["lock"]==key
        print("complete",p,a,flush=True)
    print("end",slot,flush=True)


def seal(home,key):
    lock=locked(home,key)
    reg=split(home)
    entries={}
    ledger=[]
    refs=[]
    scales={}
    base=home/FORE
    for p in PANELS:
        _,s=inputs(home,p,reg)
        scales[p]=ar.sha(s.tobytes())
        for a in range(N):
            f=base/"analytic"/p/f"{a}.json"
            q=ar.get(f)
            assert (q["panel"],q["action"],q["lock"],q["units"])==(p,a,key,scales[p])
            z=ar.load(f.with_suffix(".npz"),q["sha"])
            assert set(z)==set(LINEAR) and all(v.shape==(COUNTS[p],16) for v in z.values())
            refs.append(q)
            entries[f"ref/{p}/{a}"]=q["sha"]
    for slot in SLOTS:
        stamps=hashes(home,slot,lock)
        for tick in TICKS:
            for name in TRAINED:
                root=folder(home,slot,tick,name)
                d=ar.get(root/"proof.json")
                assert (d["slot"],d["clock"],d["name"])==(slot,tick,name)
                assert d["weight"]==stamps[name] and d["lock"]==key and d["units"]==scales
                assert len(d["timing"])==len(PANELS)
                ledger.extend(d["timing"])
                for p in PANELS:
                    h=ar.stamp(thefile(root,p))
                    assert h==d["files"][p]
                    entries[f"{slot}/{tick}/{name}/{p}"]=h
    times=base/"latency.csv"
    table(times,ledger)
    f=base/"sealed.json"
    assert len(entries)==3230
    ar.put(f,dict(split=REGISTER,lock=key,models=MODEL,entries=entries,time=ar.stamp(times),
                  analytic=refs,units=scales,auxiliary=FIELDS))
    print("sealed",ar.stamp(f),"entries",len(entries),"latency",ar.stamp(times),flush=True)


def frames(home,p,slot,tick,doc):
    raw={}
    for j in range(N):
        f=home/FORE/"analytic"/p/f"{j}.npz"
        z=ar.load(f,doc["entries"][f"ref/{p}/{j}"])
        for name,v in z.items():raw.setdefault(name,[]).append(v)
    pred={k:np.stack(v,1)for k,v in raw.items()}
    for name in TRAINED:
        f=thefile(folder(home,slot,tick,name),p)
        data=ar.load(f,doc["entries"][f"{slot}/{tick}/{name}/{p}"])
        pred[name]=data.pop("pred")
        if name==PRIMARY:audit=data.pop("audit")
        if name=="Gradient":
            for k in NEW:pred[k]=data.pop(k)
        assert not data
    assert set(pred)==set(MODEL)
    assert audit.shape==(COUNTS[p],N,len(FIELDS)+33)
    assert all(v.shape==(COUNTS[p],N,16)for v in pred.values())
    return pred,audit


if __name__=="__main__":
    job,lane,home,key=sys.argv[1:]
    if job=="seal":seal(Path(home),key)
    elif job=="linear62a":reference(Path(home),int(lane),key)
    else:
        assert job==FORE
        apply(Path(home),int(lane),key)
