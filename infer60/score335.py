"""H335. First scoring of RIGNO targets after b1155c9c3e09bafd4449707599cc628f7c9832a8."""
from pathlib import Path
import numpy as np,torch,sys
from . import frozen334 as f
from .registry import ar,save,table
from .report69 import archive
STAGE="score335a"
LOCK="ce2640e7309c6dd24dd89932a69e0f186f48d55fd1500f5c6a5a8e33a4f72833"
PRIMARY=f.PRIMARY
N=f.N
SPLITS=f.SPLITS
METRICS=f.SCORES
PANELS=f.PANELS


def verify(home):
    root=home/f.STAGE
    assert ar.stamp(root/"sealed.json")==LOCK
    doc=ar.get(root/"sealed.json")
    S,records,names=f.methods(home)
    assert doc["methods"]==ar.stamp(root/"methods.csv")
    assert doc["primary"]==PRIMARY and doc["groups"]==f.pools(records)
    assert doc["input"]==f.INPUT and doc["sources"]==f.SOURCES
    assert doc["repeats"]==f.REPEATS and doc["seed"]==f.SEED
    assert doc["metrics"]==list(METRICS)and doc["splits"]==list(SPLITS)
    return S,records,names,doc


def gpu(x):
    return torch.as_tensor(x,dtype=torch.double,device="cuda")


def truth(home,k):
    root=home/"observe301a"
    assert ar.stamp(root/"inventory.json")==f.INPUT
    key=PANELS[k]
    m=ar.get(root/"inventory.json")[key]
    v=ar.load(root/"vault"/(key+".npz"),m["vault"])
    assert m["unique"]==len(np.unique(v["group"]))==N
    assert np.array_equal(np.sort(v["group"]),np.arange(N))
    y=gpu(v["y"])
    assert y.shape==(N,2,16)and y.isfinite().all()
    return y


def contrast(x):
    return x-x.mean(-1,True)


def errors(yhat,y):
    diff=yhat-y[:,:,None]
    avg=diff.mean(-1).abs()*4.
    de=contrast(diff).norm(dim=-1)
    raw=diff.norm(dim=-1)
    ynorm=y.norm(dim=-1)
    span=contrast(y).norm(dim=-1)
    torch.testing.assert_close(raw.square(),de.square()+avg.square(),rtol=1.e-10,atol=1.e-20)
    loss=torch.stack([de,raw,avg],-1)
    base=torch.stack([span,ynorm,ynorm],-1)
    assert (base>0.).all()and loss.isfinite().all()
    return loss,base


def capture(home,k,bank,S,doc):
    pr,keys=f.pred(home,S,bank,k)
    item=[x for x in doc["banks"]if x["panel"]==PANELS[k]and x["index"]==bank]
    assert len(item)==1 and item[0]["sha"]=="|".join(keys)and item[0]["columns"]==pr.shape[2]
    return gpu(pr)


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    S,records,names,doc=verify(home)
    I=[r["index"]for r in records if r["bank"]==i]
    j=names.index(PRIMARY)
    z=records[j]
    blocks=[]
    for k,name in enumerate(PANELS):
        pred=capture(home,k,i,S,doc)
        y=truth(home,k)
        main=capture(home,k,z["bank"],S,doc)[:,:,z["local"]:z["local"]+1]
        err,base=errors(pred,y)
        prv,_=errors(main,y)
        if j in I:
            torch.testing.assert_close(prv[:,:,0],err[:,:,I.index(j)])
        den=base.sum(1)
        num=err.sum(1)
        better=(err<prv-1.e-12*base[:,:,None]).double().mean(1)
        equal=((err-prv).abs()<=1.e-12*base[:,:,None]).double().mean(1)
        both=(num<prv.sum(1)-1.e-12*den[:,None]).double()
        zero=(err<base[:,:,None]).double().mean(1)
        print(i,name,"min",num.sum(0).div(den.sum(0)).amin(0).tolist(),flush=True)
        blocks.append([x.cpu().numpy()for x in (num,den,better,equal,both,zero)])
    f0=root/f"{i}.npz"
    data=dict(zip(("num","den","win","tie","both","zero"),[np.stack(g)for g in zip(*blocks)]))
    sha=save(f0,index=np.asarray(I),**data)
    ar.put(f0.with_suffix(".json"),dict(source=LOCK,sha=sha,indices=I))
    print("end",i,flush=True)


def collect(root,locked=None):
    indices=[];files={};block=[]
    for i in range(8):
        f0=root/f"{i}.npz"
        meta=ar.get(f0.with_suffix(".json"))
        assert meta["source"]==LOCK
        if locked is not None:assert locked[str(i)]==meta["sha"]
        arr=ar.load(f0,meta["sha"])
        assert arr["index"].tolist()==meta["indices"]
        files[str(i)]=meta["sha"]
        indices.extend(meta["indices"])
        block.append(arr)
    assert indices==list(range(2877))
    base=block[0]["den"]
    assert all(np.array_equal(z["den"],base)for z in block)
    data={k:np.concatenate([z[k]for z in block],2)for k in ("num","win","tie","both","zero")}
    return files,base,data


def seal(root,home):
    S,records,names,doc=verify(home)
    files,den,d=collect(root)
    counts={};full=[];ranks=[];rates=[];families=[]
    pos=names.index(PRIMARY)
    g=doc["groups"]
    for split,sl in zip(SPLITS,[slice(None),slice(-240,None)]):
        score=d["num"][:,sl].sum(1)/den[:,sl].sum(1)[:,None,:]
        assert np.allclose(score[:,names.index(f.ZERO),:2],1.,atol=1.e-12,rtol=1.e-12)
        items=["win","tie","both","zero"]
        aux={tag:d[tag][:,sl].mean(1)for tag in items}
        for k,panel in enumerate((*PANELS,"Mean")):
            pick=lambda x:x[k]if k<2 else x.mean(0)
            A=pick(score)
            for j,r in enumerate(records):
                row=dict(panel=panel,split=split,method=names[j],group=r["group"],info=r["info"],index=j)
                for t,metric in enumerate(METRICS):row[metric]=float(A[j,t])
                full.append(row)
            for j,r in enumerate(records):
                if k==2:break
                row=dict(panel=panel,split=split,method=names[j])
                for key in items:
                    for t,metric in enumerate(METRICS[:2]):row[key+"_"+metric]=float(aux[key][k,j,t])
                rates.append(row)
            for t,metric in enumerate(METRICS):
                y=A[:,t]
                for name,idx in g.items():
                    j=idx[int(y[idx].argmin())]
                    independent=score[:,idx,t].min(1)
                    ranks.append(dict(split=split,panel=panel,metric=metric,pool=name,n=len(idx),ours=float(y[pos]),
                       best=names[j],rival=float(y[j]),advantage=float(y[j]-y[pos]),separate=float(pick(independent)),
                       rank=1+int((y[idx]<y[pos]-1.e-12).sum()),ties=int((np.abs(y[idx]-y[pos])<=1.e-12).sum())))
                    if name=="Blind"and t<2 and split=="all":
                        print(panel,metric,round(y[pos],10),names[j],round(y[j],10),"rank",ranks[-1]["rank"],"separate",round(pick(independent),10))
                for name in sorted(set(r["group"]for r in records)):
                    group=[j for j in g["Blind"]if records[j]["group"]==name]
                    j=group[int(y[group].argmin())]
                    families.append(dict(panel=panel,split=split,metric=metric,family=name,n=len(group),best=names[j],
                         score=float(y[j]),ours=float(y[pos]),ahead=int((y[group]<y[pos]-1.e-12).sum())))
    output=[]
    for title,rows in (("scores",full),("win",rates),("ranks",ranks),("families",families)):
        table(root/(title+".csv"),rows)
        output.append(title+".csv")
    ar.put(root/"sealed.json",dict(files=files,source=LOCK,primary=PRIMARY,reports={p:ar.stamp(root/p)for p in output}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*output,"sealed.json"],"pack335_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
