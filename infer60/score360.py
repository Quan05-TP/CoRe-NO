"""After both prediction ledgers are committed, score the disjoint public source groups."""
from pathlib import Path
import csv,sys
import numpy as np
import torch
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
from .linear348 import resize,right,reduce,expand,load,warm
from . import formal354,known355,transfer358,unknown359
ROOT="score360a"
KNOWN="7bdac3fa89eb41f7b66960344e8c32e7f9edc187f818e8d2fd45576b51366cf7"
UNKNOWN="21680fe751c8afac646ed32d8ef078e644153b6703f77c899cdc2456031eee04"
AXES=formal354.AXES
MODES=("known","held")
PRIMARY=("Adaptive","Joint")
TRAIN=(formal354.KINDS,transfer358.NAMES)
STATIC=(known355.NAMES,unknown359.CLASSIC)
NAMES=tuple(t+r for t,r in zip(TRAIN,STATIC))
MEDIUM=("lens","isotropic","anisotropic")
SPLITS=("lines","digits")
FEATURES=("error","range","null","scale","low","deep","shallow","pred","dot")
def manifest(home,case):
    info={}
    for j,mod in enumerate((known355,unknown359)):
        root=home/mod.ROOT
        f=root/"sealed.json"
        assert ar.stamp(f)==(KNOWN,UNKNOWN)[j]
        data=ar.get(f)
        assert tuple(data["names"])==STATIC[j]
        assert [r["path"] for r in data["fixed"]]==[f"fixed{k}.npz"for k in range(3)]
        for row in data["fixed"]:
            assert ar.stamp(root/row["path"])==row["sha"]
        f=root/"predictions.csv"
        assert ar.stamp(f)==data["ledger"]
        with f.open()as inp:rows=list(csv.DictReader(inp))
        for r in rows:
            key=(int(r["m"]),int(r["slot"]),r["axis"],r["kind"])
            if j==case:assert key not in info
            assert int(r["seed"])==(formal354,transfer358)[j].SEEDS[key[1]]
            if j==case:info[key]=(root/r["file"],r["sha"])
        assert len(rows)==480
        if j==case:fixed=[(root/r["path"],r["sha"])for r in data["fixed"]]
    assert len(info)==480
    return fixed,info

def source(home,m):
    q=torch.cat([load(home,m,s,"y",allow_score=True)for s in ("test","digit")])
    assert q.shape==(550,16384)and q.isfinite().all()and q.min()>=0 and q.max()<=1
    return q.double()
def pred(f,sha):
    assert ar.stamp(f)==sha
    with np.load(f,allow_pickle=False)as z:v=torch.from_numpy(z["pred"]).cuda().double()
    assert torch.isfinite(v).all()and v.shape[-2:]==(550,16384)
    return v
def evaluate(p,y,R,D):
    e=p-y
    z=reduce(e,R)
    co=expand(z,D)
    nu=e-co
    region=e.reshape(len(y),128,128)
    assert torch.allclose(e.square().sum(1),co.square().sum(1)+nu.square().sum(1),atol=1e-8,rtol=1e-8)
    assert reduce(nu,R).abs().max()<1e-9
    norm=lambda v:v.flatten(1).norm(dim=1)
    return torch.stack((norm(e),norm(co),norm(nu),norm(y),norm(z),norm(region[:,64:]),
                        norm(region[:,:64]),norm(p),(p*y).sum(1)),1)

def work(root,home,slot):
    start=warm()
    R=resize()
    D=right(R)
    for case in (0,1):
        fixed,info=manifest(home,case)
        y=source(home,0)
        array=[]
        for m in range(3):
            if m:assert torch.equal(y,source(home,m))
            static=[evaluate(x,y,R,D)for x in pred(*fixed[m])]
            assert len(static)==len(STATIC[case])
            axes=[]
            for axis in AXES:
                net=[evaluate(pred(*info[(m,slot,axis,k)]),y,R,D)for k in TRAIN[case]]
                axes.append(torch.stack(net+static))
            array.append(torch.stack(axes))
        values=torch.stack(array).cpu().numpy()
        assert values.shape==(3,2,len(NAMES[case]),550,len(FEATURES))
        f=root/f"err{case}_{slot}.npz"
        tag=save(f,e=values)
        ar.put(root/f"block{case}_{slot}.json",dict(sha=tag,case=case,slot=slot))
        print("ready",case,slot,round(tick()-start,1),flush=True)
    print("end",slot,tick()-start,flush=True)
def stack(root,case):
    arrays=[]
    for i in range(8):
        p=root/f"err{case}_{i}.npz"
        tag=ar.get(root/f"block{case}_{i}.json")["sha"]
        assert ar.stamp(p)==tag
        with np.load(p,allow_pickle=False)as f:arrays.append(f["e"])
    return np.stack(arrays)
def means(e):
    d=e[...,3]
    assert np.all(d>0)
    diff=e[...,0]
    ranges=e[...,1]
    null=e[...,2]
    norm=lambda v:(v/d).mean(-1)
    assert np.allclose(diff**2,ranges**2+null**2,rtol=1.e-8,atol=1.e-8)
    assert np.allclose(diff**2,e[...,5]**2+e[...,6]**2,rtol=1.e-8,atol=1.e-8)
    assert np.allclose(diff**2,d**2+e[...,7]**2-2*e[...,8],rtol=1.e-8,atol=1.e-8)
    return dict(mean=norm(diff),ratio=diff.sum(-1)/d.sum(-1),retained=norm(ranges),resize_null=norm(null),
                low=norm(e[...,4]),deep=norm(e[...,5]),shallow=norm(e[...,6]),
                null_fraction=(null**2).sum(-1)/(diff**2).sum(-1).clip(min=1e-14))

def summary(root,home):
    scores=[];seeds=[];receipts={}
    for case in (0,1):
        allvals=stack(root,case)
        for i in range(8):
            receipts[f"{case}_{i}"]=ar.get(root/f"block{case}_{i}.json")["sha"]
        for part,src in zip(SPLITS,(slice(0,500),slice(500,None))):
            e=allvals[...,src,:]
            # The mean per-source relative error would be undefined at any zero.
            # Fail closed and report the count before any aggregation.
            scale=e[0,0,0,0,:,3]
            nz=int((scale==0).sum())
            assert not nz,("undefined",case,part,nz)
            assert np.allclose(e[...,3],scale)
            assert np.allclose(e[:,:,:,len(TRAIN[case]):],e[:1,:,:,len(TRAIN[case]):])
            info=means(e)
            for j,axis in enumerate(AXES):
                for m,medium in enumerate((*MEDIUM,"macro")):
                    cell={k:(q[:,m,j]if m<3 else q[:,:,j].mean(1))for k,q in info.items()}
                    for k,name in enumerate(NAMES[case]):
                        key=dict(mode=MODES[case],part=part,axis=axis,medium=medium,method=name)
                        metrics={l:float(z[:,k].mean())for l,z in cell.items()}
                        rank=1+int((cell["mean"].mean(0)<metrics["mean"]-1e-13).sum())
                        scores.append(dict(**key,n=len(scale),zeros=nz,rank=rank,**metrics))
                        for i in range(8):
                            seeds.append(dict(**key,slot=i,seed=(formal354,transfer358)[case].SEEDS[i],
                                          mean=cell["mean"][i,k],ratio=cell["ratio"][i,k]))
                    ordering=np.argsort(cell["mean"].mean(0))
                    ours=NAMES[case].index(PRIMARY[case])
                    other=next(int(z)for z in ordering if z!=ours)
                    if m==3:print(MODES[case],part,axis,round(cell["mean"][:,ours].mean(),6),
                          int(np.where(ordering==ours)[0][0])+1,NAMES[case][other],round(cell["mean"][:,other].mean(),6))
    table(root/"scores.csv",scores)
    table(root/"replicate.csv",seeds)
    ar.put(root/"sealed.json",dict(known=KNOWN,held=UNKNOWN,errors=receipts,features=FEATURES,score=ar.stamp(root/"scores.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["scores.csv","replicate.csv","sealed.json"],"pack360_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:work(root,home,int(job))
