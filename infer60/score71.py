"""Measured transfer: reduce on each GPU, verify from original fields on CPU."""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import configure
from . import transfer71 as tr, roles71 as p, reduce70 as r, audit69 as audit, book70 as b
from .book70 import ar, SLOTS, TICKS, READERS, ACTIONS

RED="reduce71a"
AUD="audit71a"


def groups(entry):
    loc=entry["locations"]
    runs=np.array([x[0]for x in loc])
    assert len(set(map(tuple,loc)))==len(loc) and np.isin(runs,np.arange(6)).all()
    return [np.flatnonzero(runs==j)for j in range(6)]


def score(home,i,key):
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    seal=tr.file(home,tr.FORE,key)
    order=tr.file(home,tr.ORDER,seal["parent"])
    book=p.manifest(home,seal["raw"])
    dest=home/RED/str(i)
    dest.mkdir(parents=True,exist_ok=True)
    files={}
    tables=dict(evidence=[],calibration=[],direction=[],bins=[])
    to=lambda v:torch.as_tensor(v,device="cuda",dtype=torch.double)
    for s,g in p.PLANS:
        tag=p.tag(s,g)
        y=to(p.get(home,book,s,g,"answer").reshape(-1,16))
        m=len(p.END[s])
        n=len(book[tag]["locations"])
        for t in TICKS:
            name=t+tag
            choices=tr.load(home,order,i,t,s,g)
            preds=tr.load(home,seal,i,t,s,g)
            a=torch.as_tensor(choices["choice"],device="cuda",dtype=torch.long)
            field=to(preds["field"])
            w,h=to(preds["audit"]),to(choices["estimate"])
            del choices,preds
            vals,err=r.reduce(field,y,a,n,m,1)
            files[name]=b.save(dest/(name+".npz"),**{k:v.cpu().numpy()for k,v in vals.items()})
            for j,holes in enumerate(groups(book[tag])):
                if not len(holes):continue
                ids=torch.as_tensor((holes[:,None]*m+np.arange(m)).ravel(),device="cuda")
                ctx=dict(slot=i,clock=t,stride=s,gap=g,run=j)
                pack=(ctx,field[ids],y[ids],a[ids],err[ids],w[ids],h[ids])
                row,acc,bins=r.diagnostics(*pack)
                tables["evidence"].append(row)
                tables["direction"].append(r.conditional(*pack))
                tables["calibration"].extend(acc)
                tables["bins"].extend(bins)
                del pack
            print("complete",i,name,len(y),flush=True)
            del field,err,vals
    receipts={}
    for k,rows in tables.items():
        f=dest/(k+".csv")
        b.table(f,rows)
        receipts[k]=ar.stamp(f)
    ar.put(dest/"proof.json",dict(slot=i,seal=key,files=files,tables=receipts))


def proof(home,i,key):
    root=home/RED/str(i)
    doc=ar.get(root/"proof.json")
    assert doc["slot"]==i and doc["seal"]==key and len(doc["files"])==8
    return root,doc


def packed(home,i,t,s,g,key):
    root,doc=proof(home,i,key)
    name=t+p.tag(s,g)
    return ar.load(root/(name+".npz"),doc["files"][name])


def crosscheck(home,i,key):
    seal=tr.file(home,tr.FORE,key)
    order=tr.file(home,tr.ORDER,seal["parent"])
    book=p.manifest(home,seal["raw"])
    root,doc=proof(home,i,key)
    rows=[]
    for s,g in p.PLANS:
        m=len(p.END[s])
        y=p.get(home,book,s,g,"answer").reshape(-1,16)
        starts=np.arange(0,len(y),m)
        for t in TICKS:
            fields=tr.load(home,seal,i,t,s,g)["field"]
            a=tr.load(home,order,i,t,s,g)["choice"]
            assert (a[:,b.FIXED]==np.arange(6)).all()
            ref=audit.direct(lambda j:fields[:,j],y,a,starts,m,READERS,ACTIONS)
            q=audit.compare(ref,packed(home,i,t,s,g,key))
            rows.append(dict(slot=i,clock=t,stride=s,gap=g,units=len(starts),**q))
            print("complete",i,t+p.tag(s,g),q["max_score"],flush=True)
            del fields,ref
    assert len(rows)==8
    f=home/AUD/(str(i)+".csv")
    b.table(f,rows)
    ar.put(f.with_suffix(".json"),dict(slot=i,seal=key,sha=ar.stamp(f),
          proof=ar.stamp(root/"proof.json"),points=sum(q["points"]for q in rows),
          maximum=max(max(q["max_unit"],q["max_score"])for q in rows)))


if __name__=="__main__":
    stage,index,folder,key=sys.argv[1:]
    i=int(index)
    assert i in SLOTS
    configure()
    {RED:score,AUD:crosscheck}[stage](Path(folder),i,key)
    print("end",i,flush=True)
