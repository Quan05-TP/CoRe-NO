"""H242. Preserve the H233 shared inverse bank as a transfer control.

Only H240 exterior histories are loaded. Each of the seven solvers
independently receives h, q and grid size. No response labels are imported.
"""
import torch,numpy as np,sys,time
from pathlib import Path
from . import bases241 as d,bank228 as b,predict233 as p,predict201 as u
from . import predict203 as a,predict209 as k,predict215 as w,predict223 as m,predict226 as x
from .registry import ar,table,save,SLOTS
from .report69 import archive
from . import report150 as rep
STAGE="pred242a"
BRANCHES=("nonlinear","analytic","kernel","oblique","spectral","base","fine")
MODS=(u,a,k,m,x,w,w)
LABELS=(u.engine.VIEW,a.NAMES,k.NAMES,m.NAMES,x.NAMES,w.NAMES,w.NAMES)


def file(root,name,i,key):return root/f"{name}_{key}_{i}.npz"


def runone(source,branch,h,q,errors,offset):
    if source==w:return w.solo(h,q,64,branch,errors)
    if source==u:return u.safe(u.engine.solve,h,q,64,errors,offset)
    return source.safe(h,q,64,errors,offset)


def branch(root,name,i,src,key,labels,h,q):
    f=file(root,name,i,key)
    if f.with_suffix(".json").exists():
        assert ar.stamp(f)==ar.get(f.with_suffix(".json"))["sha"]
        return
    tick=lambda:d.b.clock("cuda")
    errors=[]
    start=tick()
    parts=[]
    for off in range(0,len(h),32):
        fail=[]
        out=runone(src,key,h[off:off+32],q[off:off+32],fail,0)
        errors.extend([(v+off,t)for v,t in fail])
        parts.append(out)
    pred,info,valid=[torch.cat(z)for z in zip(*parts)]
    sec=tick()-start
    assert len(errors)==int((~valid).sum()) and pred.shape==(len(h),2,len(labels),16)
    sha=save(f,pred=pred.cpu().numpy(),info=info.cpu().numpy(),valid=valid.cpu().numpy())
    ar.put(f.with_suffix(".json"),dict(panel=name,slot=i,branch=key,history=d.KEY,names=labels,
            sha=sha,records=len(h),seconds=sec,errors=errors))
    print("done",name,key,i,len(h),round(sec,2),len(errors),flush=True)


@torch.no_grad()
def run(root,home,i,subset="all"):
    d.b.timecheck()
    assert subset in ("all","analytic","slow")
    jobs=[t for t in zip(MODS,BRANCHES,LABELS)if subset=="all"or (subset=="analytic")== (t[1]in ("analytic","spectral","kernel","oblique"))]
    # Use the same partitioning rule as H201. Long lists are chunked.
    names=d.PARTS
    for name in names:
        if all(file(root,name,i,t[1]).with_suffix(".json").exists()for t in jobs):continue
        h,q=d.get(home,name,14)
        h,q=h[i::8].contiguous(),q[i::8].contiguous()
        for src,key,labels in jobs:branch(root,name,i,src,key,labels,h,q)
    print("end",i,flush=True)


def seal(root,home):
    rows=[]
    files={}
    for name in d.PARTS:
        for key,labels in zip(BRANCHES,LABELS):
            for i in SLOTS:
                f=file(root,name,i,key)
                tag=f.with_suffix(".json")
                note=ar.get(tag)
                assert (note["slot"],note["panel"],note["branch"],note["history"])==(i,name,key,d.KEY)
                assert tuple(note["names"])==tuple(labels)and note["records"]==len(range(i,d.data.counts(name),8))
                assert ar.stamp(f)==note["sha"]
                rows.append(dict(panel=name,slot=i,branch=key,records=note["records"],seconds=note["seconds"],errors=len(note["errors"])))
                files[f.name]=dict(sha=note["sha"],metadata=ar.stamp(tag))
    table(root/"timing.csv",rows)
    names=[u+"_"+v for u,labels in zip(BRANCHES,LABELS) for v in labels]
    assert len(names)==len(set(names))==233
    ar.put(root/"sealed.json",dict(history=d.KEY,branches=BRANCHES,names=names,files=files,timing=ar.stamp(root/"timing.csv")))
    print("locked",ar.stamp(root/"sealed.json"),"errors",sum(r["errors"]for r in rows),flush=True)
    archive(home,root,["sealed.json","timing.csv"],"pack242_")


def join(home,doc,name,keys=BRANCHES):
    assert doc["history"]==d.KEY
    x={}
    for k in keys:
        cells=[]
        for i in SLOTS:
            f=file(home/STAGE,name,i,k)
            v,meta=p.z.checked(f,doc["files"][f.name])
            assert (meta["slot"],meta["panel"],meta["branch"])==(i,name,k)
            cells.append(v)
        x[k]={}
        for field in cells[0]:
            val=np.empty((d.data.counts(name),*cells[0][field].shape[1:]),dtype=cells[0][field].dtype)
            for i,cell in enumerate(cells):val[i::8]=cell[field]
            x[k][field]=torch.as_tensor(val,device="cuda")
    return x


if __name__=="__main__":
    folder,home,i,*opts=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i),*opts)
