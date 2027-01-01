"""H296 full signed inverse fits. Generate predictions from exterior only."""
from pathlib import Path
import torch,numpy as np,sys
from . import offset296 as a,predict290 as b,predict291 as c
from .registry import ar,save,table,SLOTS
from .report69 import archive
STAGE="pred296a"
NAMES=tuple("Level_"+k for k in a.NAMES)
m=b.m
d=b.d
file=b.file


INPUT="74009c33a9b48f0b5b6fb3b6fda46801f1561acad35aa74cdc01c907be12aa62"


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    d.b.timecheck()
    docs=m.load(home/b.STAGE,INPUT)
    ref=m.load(home/c.STAGE,"2c195ec3450ecc7171361387462d99ddc86155708fb16800ee55c1a01aa4059b")
    for k in d.PARTS[::-1]:
        f=file(root,k,i)
        tag=f.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(f)==ar.get(tag)["sha"]
            continue
        h,q=[x[i::8].contiguous()for x in d.get(home,k,14)]
        start=m.timed()
        path=file(home/b.STAGE,k,i)
        prev,r=m.check(path,docs["files"][path.name])
        assert (r["panel"],r["slot"],r["key"])==(k,i,d.KEY)
        params,source=[torch.as_tensor(prev[key],device="cuda")for key in ("params","bank")]
        old,_=m.check(file(home/c.STAGE,k,i),ref["files"][path.name])
        base=torch.as_tensor(old["pred"],device="cuda")
        v,t,y,z=a.solve(h,q,params,source,base)
        elapsed=m.timed()-start
        assert v.shape==(len(h),2,len(NAMES),16)
        assert all(x.isfinite().all()for x in (v,t,y,z,params))
        delta=0.
        alt,meta=a.decide(y.flip(1),z.flip(1),source.flip(1),base.flip(1))
        delta=float((v-alt.flip(1)).abs().amax())
        assert delta<.0000001
        sha=save(f,pred=v.cpu().numpy(),state=t.cpu().numpy(),bank=y.cpu().numpy(),
                 evidence=z.cpu().numpy(),params=params.cpu().numpy())
        ar.put(tag,dict(panel=k,slot=i,sha=sha,key=d.KEY,seconds=elapsed,count=len(h),solo=delta))
        print("done",k,i,round(elapsed,2),flush=True)
    print("end",i,flush=True)


def read(home,k,doc):
    data=[]
    for i in SLOTS:
        f=file(home/STAGE,k,i)
        x,r=m.check(f,doc["files"][f.name])
        assert (r["panel"],r["slot"],r["key"])==(k,i,d.KEY)
        data.append({key:torch.as_tensor(t,device="cuda")for key,t in x.items()})
    return {key:m.scatter([v[key]for v in data])for key in data[0]}


def seal(root,home):
    files={}
    rows=[]
    check=[]
    for k in d.PARTS:
        arr=[]
        for i in SLOTS:
            f=file(root,k,i)
            tag=f.with_suffix(".json")
            r=ar.get(tag)
            assert (r["panel"],r["slot"],r["key"])==(k,i,d.KEY)
            rows.append({key:v for key,v in r.items()if key not in ("sha","key")})
            files[f.name]=dict(sha=r["sha"],metadata=ar.stamp(tag))
            arr.append(ar.load(f,r["sha"])["state"])
        info=np.concatenate(arr).reshape(-1,len(a.FIELDS))
        for j,n in enumerate(a.FIELDS):
            vals=info[:,j]
            check.append(dict(panel=k,feature=n,low=np.quantile(vals,.1),median=np.median(vals),high=np.quantile(vals,.9)))
        print(k,*[round(z,5)for z in np.median(info,0)[:8]],flush=True)
    table(root/"runtime.csv",rows)
    table(root/"fitting.csv",check)
    ar.put(root/"sealed.json",dict(files=files,names=NAMES,source=INPUT,input=d.KEY,runtime=ar.stamp(root/"runtime.csv"),
                fitting=ar.stamp(root/"fitting.csv"),state=a.FIELDS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["runtime.csv","fitting.csv","sealed.json"],"pack296_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
