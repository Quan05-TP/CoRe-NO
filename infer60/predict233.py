"""H233. Freeze predictions and calibration before any external response is read."""
from pathlib import Path
import sys,torch,numpy as np
from . import bank232 as z,select233 as rule,fit231 as fit,calibrate230 as cal
from .registry import ar,table,save,SLOTS
from .report69 import archive
from . import report150 as rep
STAGE="pred233a"
BANK="ade438c8e60b437838dc3b29caaa84ac726b7ef479fa29ebfe51a9e022b27604"
TRAIN="a5428f403928bd84eb9fa55439d27dbe14f64a5ed3b285ec3d5cbb202f8d220f"
CAL="20ed569c6f03ac52c6b5c063f2f616d21a6ecbf414bb5c46b56206abadd9aee2"
CLOCKS=fit.TRACKS
PANELS=z.p.PARTS


def file(root,name,i,clk):return root/f"{name}_r{i}_{clk}.npz"


def identity(i,clk,name):
    return dict(slot=i,clock=clk,panel=name,fit=TRAIN,calibration=CAL,bank=BANK)


def read(root,doc,i,clk,k):
    f=file(root,k,i,clk)
    values,m=z.checked(f,doc["files"][f.name])
    assert m["identity"]==identity(i,clk,k)and m["names"]==doc["names"]
    return values


def replay(data,extra,nets,org,rad):
    # Exchange queries and reverse all trajectories, keeping every
    # diagnostic and candidate with its own measurement packet.
    idx=torch.arange(len(org)-1,-1,-1,device="cuda")
    alt,v,b,s=rule.infer(tuple(x[idx]for x in data),{k:x[idx]for k,x in extra.items()},nets)
    dif=(alt-org[idx]).abs().max()
    a=(b-rad[idx]).abs().max()
    return float(dif),float(a)


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    z.p.b.timecheck()
    bank=z.load(home/z.STAGE,BANK)
    trained=z.load(home/fit.STAGE,TRAIN)
    assert bank["locks"]==z.LOCK
    dat,y,x=cal.data(home,CAL)
    tick=lambda:z.p.b.clock("cuda")
    models={}
    profiles={}
    records=[]
    for clk in CLOCKS:
        nets=fit.restore(home/fit.STAGE,i,clk,trained)
        models[clk]=nets
        out,labels,radius,stats=rule.infer(dat,x,nets)
        factor,cover=rule.calibrate(y,out,labels,radius)
        profiles[clk]=factor
        print("cal",i,clk,factor[0].tolist(),flush=True)
        for j,k in enumerate(rule.READS):
            for u,v in enumerate(rule.PROFILE):
                records.append(dict(slot=i,clock=clk,model=k,profile=v,multiplier=float(factor[j,u]),
                            fraction=float(cover[j,u]),records=len(y)//2))
    for k in PANELS[i:]+PANELS[:i]:
        data,extra,values,m=z.read(home,k,bank)
        n=m["count"]
        for clk in CLOCKS:
            f=file(root,k,i,clk)
            if f.with_suffix(".json").exists():
                assert ar.stamp(f)==ar.get(f.with_suffix(".json"))["sha"]
                continue
            t0=tick()
            out,names,radius,stats=rule.infer(data,extra,models[clk])
            t1=tick()
            assert names==labels and len(out)==2*n
            proof=rule.witness(data,models[clk],out[:,names.index("Intersection")],stats)
            t2=tick()
            gap,dr=replay(data,extra,models[clk],out,radius)
            t3=tick()
            proof.update(pred=out,stats=stats,rad=radius,calibrated=radius*profiles[clk])
            assert all(len(v)==2*n for v in proof.values())
            sha=save(f,**{a:v.reshape(n,2,*v.shape[1:]).cpu().numpy()for a,v in proof.items()})
            timing=dict(slot=i,panel=k,clock=clk,records=n,elapsed=t1-t0,audit=t2-t1,replay=t3-t2,
                exchange=gap,radius_gap=dr,variance_error=float(proof["numeric"].max()),
                max_premises=int(proof["accepted"].sum(1).max()))
            ar.put(f.with_suffix(".json"),dict(identity=identity(i,clk,k),sha=sha,timing=timing,names=names))
        print(k,n,gap,dr,flush=True)
    table(root/f"cal{i}.csv",records)
    print("end",i,flush=True)


def seal(root,home):
    rows=[]
    names=None
    files={}
    for k in PANELS:
        for i in SLOTS:
            for clk in CLOCKS:
                f=file(root,k,i,clk)
                tag=f.with_suffix(".json")
                a=ar.get(tag)
                assert a["identity"]==identity(i,clk,k)and ar.stamp(f)==a["sha"]
                if names is None:names=a["names"]
                assert a["names"]==names
                rows.append(a["timing"])
                files[f.name]=dict(sha=a["sha"],metadata=ar.stamp(tag))
    assert len(files)==368 and len(set(names))==len(names)
    records=[v for i in SLOTS for v in rep.read(root/f"cal{i}.csv")]
    assert len(records)==16*len(rule.READS)*len(rule.PROFILE)
    table(root/"calibration.csv",records)
    table(root/"timing.csv",rows)
    doc=dict(files=files,names=names,primary=rule.PRIMARY,reads=rule.READS,fields=rule.FIELDS,
            profile=rule.PROFILE,train=TRAIN,bank=BANK,pool=CAL,timing=ar.stamp(root/"timing.csv"),
            calibration=ar.stamp(root/"calibration.csv"))
    ar.put(root/"sealed.json",doc)
    print("rules",len(names),"heldout",sum(a["records"]for a in rows)//16)
    for k in ("exchange","radius_gap","variance_error","max_premises"):print(k,max(v[k]for v in rows))
    print("locked",ar.stamp(root/"sealed.json"),flush=True)
    archive(home,root,["timing.csv","sealed.json","calibration.csv"],"pack233_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
