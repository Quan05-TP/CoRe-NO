"""H336. Trajectory resampling with all eligible competitors reselected."""
from pathlib import Path
import torch,sys,numpy as np
from . import score335 as s
from .registry import ar,save,table
from .report69 import archive
f=s.f
LOCK="3482793ef55addbb055df77e3ee568d4b00690a9986104f7383be005b25d7eed"
STAGE="boot336a"
R=f.REPEATS
SEED=f.SEED
D=f.D
JOBS=tuple((h,t)for h in range(2)for t in range(3))
SELECT=(*f.PANELS,"Fixed","Separate")
def source(home):
    p=home/s.STAGE
    assert ar.stamp(p/"sealed.json")==LOCK
    meta=ar.get(p/"sealed.json")
    assert meta["source"]==s.LOCK and meta["primary"]==s.PRIMARY
    return meta


def draw(n,seed,beg=0,end=R):
    rng=np.random.default_rng(seed)
    # Use the same mass for all methods, clocks and score components.
    a=rng.multinomial(n,np.full(n,1./n),size=end)[beg:]
    return s.gpu(np.concatenate([np.ones((1,n)),a],0))


def compare(x,indices,names,pos,label,rows,split,metric):
    # x is (2, reps+1, methods)
    y=x[:,:,indices]
    best,which=y.min(-1)
    mean=y.mean(0)
    fixed,ix=mean.min(-1)
    actual=x[:,:,pos]
    def one(panel,own,other,choice,scores):
        diff=other-own
        crit=torch.quantile(diff[1:],diff.new_tensor([.025,.975,.00625,.99375,.5]))
        low,high,bonlow,bonhigh,med=crit.tolist()
        status="win"if bonlow>0 else "loss"if bonhigh<0 else "open"
        prob=float((diff[1:]>1.e-12).double().mean())
        if choice.ndim==2:
            sel="|".join(names[indices[j]]for j in choice[:,0].tolist())
            same=(choice[:,1:]==choice[:,:1]).all(0)
        else:
            sel=names[indices[int(choice[0])]]
            same=choice[1:]==choice[0]
        rows.append(dict(split=split,metric=metric,pool=label,panel=panel,ours=float(own[0]),rival=sel,
           other=float(other[0]),gain=float(diff[0]),percent=100.*float(diff[0])/max(float(other[0]),1.e-33),
           low=low,high=high,low4=bonlow,high4=bonhigh,median=med,positive=prob,
           reselected=float((~same).double().mean()),conclusion=status))
    for k in range(2):one(SELECT[k],actual[k],best[k],which[k],y[k])
    one("Fixed",actual.mean(0),fixed,ix,mean)
    one("Separate",actual.mean(0),best.mean(0),which,mean)


def reduce(home,meta,t,sl):
    num=[]
    for i in range(8):
        key=meta["files"][str(i)]
        q=ar.load(home/s.STAGE/f"{i}.npz",key)
        x=q["den"][:,sl,t]
        if not i:den=x
        else:assert np.array_equal(den,x)
        num.append(q["num"][:,sl,:,t])
    return s.gpu(np.concatenate(num,2)),s.gpu(den)


def compute(home,split,t,meta):
    sl=slice(-240,None)if split else slice(None)
    a,d=reduce(home,meta,t,sl)
    scores=[]
    for j in range(2):
        m=draw(len(d[j]),SEED+split*100+j)
        result=(m@a[j])/(m@d[j])[:,None]
        torch.testing.assert_close(result[0],a[j].sum(0)/d[j].sum())
        torch.testing.assert_close(result[17],(a[j]*m[17,:,None]).sum(0)/(d[j]*m[17]).sum())
        scores.append(result)
    return torch.stack(scores)


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    S,recs,names,doc=s.verify(home)
    meta=source(home)
    pos=names.index(s.PRIMARY)
    # Two additional GPUs run a second, independent direct-index
    # numerical check of 24 resamples for each full-test primary metric.
    if i>5:
        t=i-6
        raw,den=reduce(home,meta,t,slice(None))
        cols=doc["groups"]["Blind"]
        samples=[]
        for k in range(2):
            m=draw(len(den[k]),SEED+k,end=24)
            ret=[]
            for z in m:
                ids=torch.arange(len(z),device=z.device).repeat_interleave(z.long())
                u=raw[k,ids].sum(0)/den[k,ids].sum()
                ret.append(u)
            samples.append(torch.stack(ret))
        pairs=torch.stack(samples).mean(0)
        gain=pairs[:,cols].amin(1)-pairs[:,pos]
        ar.put(root/f"{i}.json",dict(check=gain.tolist(),source=LOCK))
    else:
        split,t=JOBS[i]
        x=compute(home,split,t,meta)
        rows=[]
        for label,indices in doc["groups"].items():
            compare(x,indices,names,pos,label,rows,f.SPLITS[split],f.SCORES[t])
        test=x[:,:25].mean(0)
        gain=test[:,doc["groups"]["Blind"]].amin(1)-test[:,pos]
        ar.put(root/f"{i}.json",dict(rows=rows,check=gain.tolist(),source=LOCK))
    print("end",i,flush=True)


def seal(root,home):
    data=[ar.get(root/f"{i}.json")for i in range(8)]
    rows=[]
    for d in data:
        assert d["source"]==LOCK
        rows+=d.get("rows",[])
    check=max(float(np.max(np.abs(np.array(data[i]["check"])-data[i+6]["check"])))for i in range(2))
    assert check<1.e-12
    assert len(rows)==6*4*len(f.BOOT)
    table(root/"compare.csv",rows)
    for x in rows:
        if x["split"]=="all"and x["pool"]=="Blind"and x["metric"]!="level":
            print(x["panel"],x["metric"],x["rival"],*(round(x[k],10)for k in ("gain","low4","high4")),x["conclusion"])
    ar.put(root/"sealed.json",dict(source=LOCK,seed=SEED,repeats=R,check=check,report=ar.stamp(root/"compare.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["compare.csv","sealed.json"],"pack336_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
