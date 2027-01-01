"""H215. Replay both grouped branches one recording at a time.

Keep the archived batch versions for comparison. All recomputed outputs
are locked separately. The two requests in a recording share only history.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import predict201 as p,predict207 as a,predict210 as b,dev211 as r,engine206 as w
from .registry import ar,save,table,SLOTS
from .report69 import archive
ROOT="pred215a"
NAMES=w.VIEW
KINDS=("base","fine")
OLD=("27dfee153ea6fa1a5268fac2a619e5e9113779846e055e3da98e6108882ca3ba","80a39d00a33779fba0a06a141a0867d434885344f06ad0ab982551a67547f1c9")
assert len(OLD[0])==len(OLD[1])==64


def plans():
    # Put the expensive high-resolution Burgers runs first.
    panels=sorted(p.ordered(),key=lambda k:0 if k.endswith("_Burgers")else 1)
    return (*[(v,s) for v in panels for s in reversed(KINDS)],
            *[("dev"+str(j),s)for j in (10,14,*[v for v in range(24)if v not in (10,14)])for s in KINDS])


def path(root,panel,j,branch):
    return root/f"{branch}_{panel}_s{j}.npz"


def get(home,name,slot):
    if name.startswith("dev"):
        j=int(name[3:])
        for u,label,h,q,thunk in r.cases(home,j%8):
            if u==j:
                assert label==r.SUBJECTS[u]
                return h[slot::8].contiguous(),q[slot::8].contiguous(),128,"dev"
        raise ValueError(name)
    h,q,n,key=p.observed(home,name)
    return h[slot::8].contiguous(),q[slot::8].contiguous(),n,key


@torch.no_grad()
def solo(h,q,n,branch,errors):
    module=a if branch=="base"else b
    pairs=[module.safe(h[i:i+1].clone(),q[i:i+1].clone(),n,errors,i) for i in range(len(h))]
    return tuple(torch.cat(parts)for parts in zip(*pairs))


@torch.no_grad()
def run(root,home,i):
    p.b.timecheck()
    tick=lambda:p.b.clock("cuda")
    for name,key in plans():
        f=path(root,name,i,key)
        if f.with_suffix(".json").exists():
            assert ar.stamp(f)==ar.get(f.with_suffix(".json"))["sha"]
            continue
        h,q,n,lock=get(home,name,i)
        errors=[]
        t=tick()
        z,v,flag=solo(h,q,n,key,errors)
        sec=tick()-t
        assert z.shape==(len(h),2,len(NAMES),16)and len(errors)==int((~flag).sum())
        sha=save(f,pred=z.cpu().numpy(),info=v.cpu().numpy(),valid=flag.cpu().numpy())
        ar.put(f.with_suffix(".json"),dict(panel=name,slot=i,key=lock,grid=n,count=len(h),branch=key,
               names=NAMES,sha=sha,errors=errors,seconds=sec))
        print("completed",name,key,i,len(errors),round(sec,2),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    entries={}
    costs=[]
    docs={}
    for mod,digest in zip((a,b),OLD):
        f=home/mod.ROOT/"sealed.json"
        assert ar.stamp(f)==digest
        docs[mod.ROOT]=ar.get(f)
    for name,key in plans():
        for i in SLOTS:
            f=path(root,name,i,key)
            tag=f.with_suffix(".json")
            item=ar.get(tag)
            assert ar.stamp(f)==item["sha"] and tuple(item["names"])==NAMES
            assert (item["branch"],item["slot"],item["panel"])==(key,i,name)
            assert item["key"]==("dev" if name.startswith("dev")else p.KEYS[0 if name in p.shifted.PARTS else 1 if name in p.native.PARTS else 2])
            entries[f.name]=dict(sha=item["sha"],metadata=ar.stamp(tag))
            deviation=dict(max_all="",max_press="",family="",changed="")
            if not name.startswith("dev"):
                old=a.ROOT if key=="base"else b.ROOT
                t=p.path(home/old,name,i)
                y=ar.load(t,docs[old]["files"][t.name]["sha"])
                z=ar.load(f,item["sha"])
                gap=np.abs(z["pred"]-y["pred"])
                assert gap.shape==(item["count"],2,len(NAMES),16)
                changed=z["info"][:,0,w.INFO.index("family")]!=y["info"][:,0,w.INFO.index("family")]
                deviation=dict(max_all=gap.max(),max_press=gap[:,:,0].max(),
                               family=changed.sum(),changed=(gap[:,:,0].max((1,2))>1.e-6).sum())
            costs.append(dict(panel=name,branch=key,slot=i,failures=len(item["errors"]),count=item["count"],seconds=item["seconds"],**deviation))
    assert len(entries)==8*len(plans())
    table(root/"times.csv",costs)
    ar.put(root/"sealed.json",dict(history=p.KEYS,files=entries,names=NAMES,times=ar.stamp(root/"times.csv"),old=OLD))
    valid=[v for v in costs if v["family"]!=""]
    print("press",max(x["max_press"]for x in valid),"above",sum(x["changed"]for x in valid),"families",sum(x["family"]for x in valid))
    print("locked",ar.stamp(root/"sealed.json"),"failed",sum(v["failures"]for v in costs),flush=True)
    archive(home,root,["times.csv","sealed.json"],"pack215_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==ROOT
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
