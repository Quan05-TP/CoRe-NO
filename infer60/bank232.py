"""H232. Rejoin observation-only prediction shards and seal the bank.

No answers are opened here. Batch-sensitive H207/210 are comparison
columns only, and never contribute to the inputs to the deployed rule.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import predict201 as p,predict215 as solo,bank228 as b
from .registry import ar,save,table,SLOTS
from .score173 import checked
from .report69 import archive

STAGE="bank232a"
LOCK={
    "pred190a":"66bed6e01591c6214ce4c955bebf3ad11c9e0feebd4e034cc2d3a68ed0aa8fc5",
    "pred201a":"df8c9b837b227d062b59ca7fe5cbab443e6856c9651b31d7465da67d5c414f41",
    "pred201b":"c0de3b80e202dadd6e401c379b8f711d8b5241e18f57568ba4b58bc162b2db1e",
    "pred203a":"49d6e28b82c4ebb6c6d31a0f9173577a11d1d6e3bd1e0c5ec6b707a3ed96942c",
    "pred207a":"27dfee153ea6fa1a5268fac2a619e5e9113779846e055e3da98e6108882ca3ba",
    "pred209a":"789dcf4899524e3728719b49fe91db0d2e8908a721c6783ef0f7dae9a0430aff",
    "pred210a":"80a39d00a33779fba0a06a141a0867d434885344f06ad0ab982551a67547f1c9",
    "pred215a":"6da779098ae7db867470aa0884925e0be8f0e20d758fedd5e8118cedc8daf8dd",
    "pred223a":"0e83750b8b4dc5380657df5d97d669bccdb0014f165658f3389ffcfa05de3dda",
    "pred226a":"9d92bc711f7a5b8b1355f22adda0f59444d15d9444a4ef11352886ccf25b2240",
}
CASES=(("nonlinear","pred201a"),("analytic","pred203a"),("kernel","pred209a"),
       ("base","pred215a"),("fine","pred215a"),("oblique","pred223a"),("spectral","pred226a"))
BATCH=(("batchbase","pred207a"),("batchfine","pred210a"))


def roster(name):
    end=()if name in p.native.PARTS else (("frozen","pred201b" if name in p.SYN else "pred190a"),)
    return CASES+end+BATCH


def load(root,key):
    k=root/"sealed.json"
    assert ar.stamp(k)==key
    return ar.get(k)


def join(home,docs,branch,folder,name,key,n):
    cells=[]
    sec=0.
    failures=0
    doc=docs[folder]
    for i in SLOTS:
        file=solo.path(home/folder,name,i,branch)if folder==solo.ROOT else p.path(home/folder,name,i)
        v,m=checked(file,doc["files"][file.name])
        assert (m["key"],m["slot"],m["panel"])==(key,i,name)
        assert m.get("grid",n)==n and m["names"]==doc["names"]
        if folder==solo.ROOT:assert m["branch"]==branch
        assert len(m["errors"])==int((~v["valid"]).sum())
        assert v["pred"].shape[1:]==(2,len(m["names"]),16)
        sec+=m["seconds"]
        cells.append(v)
        failures+=len(m["errors"])
    dense={}
    for k in cells[0]:
        # Inverse of the i::8 partition, including both requests.
        t=np.stack([a[k]for a in cells],axis=1)
        value=t.reshape(-1,*t.shape[2:])
        for i,x in enumerate(cells):assert np.array_equal(value[i::8],x[k])
        dense[k]=torch.as_tensor(value,device="cuda")
    names=[branch+"_"+k for k in doc["names"]]
    return dense,names,dict(panel=name,branch=branch,stage=folder,count=len(dense["valid"]),
                          seconds=sec,failures=failures,active=int(not branch.startswith("batch")))


def file(root,name):return root/(name+".npz")


def read(home,name,doc,device="cuda"):
    f=file(home/STAGE,name)
    v,m=checked(f,doc["files"][f.name])
    assert m["panel"]==name and m["names"]==doc["names"][name]
    to=lambda z:torch.as_tensor(z,device=device)
    return tuple(to(v["var"+str(k)])for k in range(5)),{k[2:]:to(v[k])for k in v if k.startswith("x_")},v,m


@torch.no_grad()
def run(root,home,i):
    p.b.timecheck()
    docs={k:load(home/k,t)for k,t in LOCK.items()}
    for name in p.PARTS[i::8]:
        f=file(root,name)
        if f.with_suffix(".json").exists():
            assert ar.get(f.with_suffix(".json"))["sha"]==ar.stamp(f)
            continue
        h,q,n,key=p.observed(home,name)
        active={}
        candidates=[]
        names=[]
        costs=[]
        for branch,folder in roster(name):
            values,labels,cost=join(home,docs,branch,folder,name,key,n)
            assert len(h)==cost["count"]
            if cost["active"]:active[branch]=values
            candidates.append(values["pred"].double())
            names.extend(labels)
            costs.append(cost)
        assert len(set(names))==len(names)
        tick=lambda:p.b.clock("cuda")
        start=tick()
        block,extra=b.build(q,active)
        raw=torch.cat(candidates,2)
        end=tick()
        ok=torch.stack([a["valid"]for a in active.values()],1)
        # Hold generator diagnostics without passing labels to a decision.
        w=b.d.w
        ref=lambda key,k:active[key]["info"][:,:,w.INFO.index(k)]
        prop=torch.stack([ref(k,v) for k in ("base","fine") for v in ("age","family","cv","hold","prior")],-1)
        obj={"var"+str(k):v for k,v in enumerate(block)}
        obj.update({"x_"+k:v for k,v in extra.items()})
        obj.update(raw=raw,valid=ok,physics=prop)
        sha=save(f,**{k:v.cpu().numpy()for k,v in obj.items()})
        ar.put(f.with_suffix(".json"),dict(panel=name,sha=sha,names=names,grid=n,source=key,
               cost=costs,count=len(h),seconds=end-start,methods=list(active)))
        print(name,len(h),len(names),sum(x["failures"]for x in costs),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    files={}
    names={}
    costs=[]
    for name in p.PARTS:
        f=file(root,name)
        tag=f.with_suffix(".json")
        r=ar.get(tag)
        assert r["panel"]==name and ar.stamp(f)==r["sha"] and r["count"]==(200 if name in p.shifted.PARTS else 256)
        files[f.name]=dict(sha=r["sha"],metadata=ar.stamp(tag))
        names[name]=r["names"]
        costs.extend(r["cost"])
        costs.append(dict(panel=name,branch="assemble",stage=STAGE,count=r["count"],seconds=r["seconds"],failures=0,active=1))
    assert len(names)==23 and len(set(tuple(v)for v in names.values()))==2
    table(root/"expense.csv",costs)
    ar.put(root/"sealed.json",dict(files=files,names=names,history=p.KEYS,locks=LOCK,expense=ar.stamp(root/"expense.csv")))
    print("ranges",sorted(set(map(len,names.values()))),"methods",flush=True)
    print("locked",ar.stamp(root/"sealed.json"),"failed",sum(v["failures"]for v in costs),flush=True)
    archive(home,root,["expense.csv","sealed.json"],"pack232_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
