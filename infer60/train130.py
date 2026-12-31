"""A common decision layer under equal training and information restrictions.

Only old source features are used. No identifiers enter the model. Mask
both the predicted value and the evidence for the corresponding route
when training a deletion. Never tune a method on the reserved panels.
"""
from pathlib import Path
import io,time,torch,numpy as np
from . import dev129 as dev,qp129 as m,policy123 as obs,data122 as d
from . import current117 as lead,control118 as refs
from .registry import ar,table
from .design80 import ctr,rms

SELECTION="adapt130a"
CLOCKS=("time","fixed","early")
KEY117="166aebd69f7d7bcdd6d1d6603d3e9ae8b6c095cfdec64183a8766de1f3b7b164"
BASE="Current117"
LEARNERS=lead.ARMS+refs.ARMS
SHARED=LEARNERS+("H53",)
EXTRA=("OmitRead","OmitLaw","OmitBoth","NoBias","Point","Wide","Diag")
NORMAL="Envelope"
STEPS=384
BATCH=dev.BATCH
RATE=.0027
GAPS=dev.GAPS


def spec(label):
    assert label in SHARED+EXTRA,label
    read=label if label in SHARED else BASE
    policy=label if label in ("NoBias","Point","Wide","Diag")else NORMAL
    if label in ("OmitRead","OmitBoth"):read=None
    return read,policy


def labels(k):
    return {117:lead.ARMS+EXTRA,118:refs.ARMS,53:("H53",)}[k]


def groups(k):
    return [(label,clk)for clk in CLOCKS for label in labels(k)
            if clk=="time" or label not in ("OmitRead","OmitBoth","H53")]


def alias(label,clk):return "time"if label in ("OmitRead","OmitBoth","H53")else clk


def path(root,label,clk,i):return root/f"{label}_{alias(label,clk)}_{i}.pt"


def pack(joined,label):
    fields,expert,band,x,checks=joined
    omit_law=label in ("OmitBoth","OmitLaw")
    omit_read=label in ("OmitBoth","OmitRead")
    if omit_law or omit_read:
        fields=fields.clone()
        expert=expert.clone()
    # The common estimator f[:,:,A] is solely a spatial replay mixture.
    # No state or neural-reader diagnostics enter its construction.
    if omit_law:
        fields[:,:,m.a.S]=fields[:,:,m.a.A]
        expert[:,:,m.a.S]=0.
        checks=torch.zeros_like(checks)
    if omit_read:
        fields[:,:,m.a.R]=fields[:,:,m.a.A]
        expert[:,:,m.a.R]=0.
    base,state,reader,h,b=m.pack(fields,expert,band,x,checks)
    # With constant placeholders the corresponding movement can still
    # affect the gain. Remove it from the eligible set below.
    return base,state,reader,h,b


def read(home,p,g,i,clk,name,hist):
    if name is None:return torch.zeros_like(hist)
    if name=="H53":return hist
    stage=int(name[-3:])
    f=home/f"valid{stage}a"/f"{p}_{g}_{clk}_{i}.npz"
    note=ar.get(f.with_suffix(".json"))
    ref=ar.stamp(home/f"selected{stage}a"/"weights.json")
    assert ref==note["key"] and (stage!=117 or ref==KEY117)
    return torch.from_numpy(ar.load(f,note["sha"])["pred"])[:,:,note["labels"].index(name)]


def build(home,p,g,i,label,clk,records=None):
    r=d.get(home,p,g,i) if records is None else records[p,g]
    a=read(home,p,g,i,clk,spec(label)[0],r["history"])
    parts=pack(obs.join(r,a),label)
    return parts,r["y"].flatten(0,1),r["scale"].flatten()


def digest(v):return ar.sha(v.cpu().contiguous().numpy().tobytes())


def fit(root,home,i,clk,label,records):
    start=time.monotonic()
    target=path(root,label,clk,i)
    side=target.with_suffix(".json")
    if side.is_file():
        assert ar.get(side)["model"]==ar.stamp(target)
        return
    name,opt=spec(label)
    if label in ("OmitRead","OmitBoth","OmitLaw"):opt=label
    data={(p,g):build(home,p,g,i,label,clk,records)for p in d.TRAIN for g in GAPS}
    payload=dev.prepare(data,d.TRAIN,"cpu")
    values,prob=payload
    gen=torch.Generator().manual_seed(dev.SEED+1500+i)
    schedule=torch.multinomial(prob,STEPS*BATCH,True,generator=gen).view(STEPS,BATCH)
    key=dict(draw=digest(schedule),prob=digest(prob),truth=digest(values[-2]),
             scale=digest(values[-1]),evidence=digest(values[3]),contrast=digest(values[4]),
             state=digest(values[1]),reader=digest(values[2]))
    reader_key=ar.stamp(home/f"selected{name[-3:]}a"/"weights.json") if name in LEARNERS else "none"
    t0=time.monotonic()
    for model,k,dt in dev.train(payload,opt,i,limit=STEPS,rate=RATE,tape=schedule):pass
    t1=time.monotonic()
    assert k==STEPS and all(w.isfinite().all()for w in model.parameters())
    buffer=io.BytesIO()
    torch.save(model.state_dict(),buffer)
    record=dict(method=label,clock=clk,slot=i,features=name or "none",policy=opt,steps=k,lr=RATE,
       batch=BATCH,count=len(prob),samples=k*BATCH,parameters=sum(w.numel()for w in model.parameters()),
       prepare=t0-start,seconds=t1-t0,model=ar.sha(buffer.getvalue()),selected=reader_key,**key)
    ar.write(target,buffer.getvalue())
    ar.put(side,record)
    print("done",i,clk,label,round(t0-start,3),round(t1-t0,3),flush=True)


def train(root,home,j,total,stage):
    torch.set_num_threads(1)
    start=time.time()
    slots=list(range(8))
    plan=[(i,clk,k)for i in slots for k,clk in groups(stage)]
    active={}
    print("jobs",j,total,len(plan[j::total]),flush=True)
    for i,clk,label in plan[j::total]:
        if i not in active:
            active.clear()
            active[i]={(n,g):d.get(home,n,g,i)for n in d.TRAIN for g in GAPS}
        fit(root,home,i,clk,label,active[i])
    print("end",stage,j,round(time.time()-start,1),flush=True)


def seal(root,home):
    rows=[]
    names={}
    for i in range(8):
        keys=set()
        for stage in (117,118,53):
            key=ar.stamp(home/f"selected{stage}a"/"weights.json") if stage!=53 else "none"
            for label,clk in groups(stage):
                f=path(root,label,clk,i)
                rec=ar.get(f.with_suffix(".json"))
                assert (rec["method"],rec["clock"],rec["slot"])==(label,clk,i)
                assert rec["model"]==ar.stamp(f)
                name=spec(label)[0]
                assert rec["selected"]==(key if name in LEARNERS else "none")
                assert (rec["steps"],rec["batch"],rec["lr"])==(STEPS,BATCH,RATE)
                keys.add(tuple(rec[t]for t in ("parameters","samples","count","truth","scale","draw","prob")))
                rows.append(rec)
                assert f.name not in names
                names[f.name]=rec["model"]
        assert len(keys)==1
    assert len(set(r["draw"]for r in rows))==8
    table(root/"ledger.csv",rows)
    ar.put(root/"weights.json",dict(models=names,
       steps=STEPS,sources=d.TRAIN,ledger=ar.stamp(root/"ledger.csv")))
    print("locked",len(names),ar.stamp(root/"weights.json"),flush=True)


def load(root,key,label,clk,i):
    f=path(root,label,clk,i)
    assert key[f.name]==ar.stamp(f)
    opt=label if label in ("OmitRead","OmitBoth","OmitLaw") else spec(label)[1]
    model=m.Policy(opt)
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
    return model.eval()


if __name__=="__main__":
    import sys
    job,home,stage,*args=sys.argv[1:]
    if stage=="seal":seal(Path(job),Path(home))
    else:train(Path(job),Path(home),int(args[0]),int(args[1]),int(stage))
