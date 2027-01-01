"""H287. Two sealed inverse banks for ZEBRA, external packets only."""
from pathlib import Path
import torch,numpy as np,sys
from . import bases285 as d,dispersion280 as a,green287 as b,compare266 as m
from .registry import ar,save,table,SLOTS
from .report69 import archive
STAGE="pred287a"
NAMES=tuple("Dispersion_"+k for k in a.NAMES)+tuple("Boundary_"+k for k in b.NAMES)


def file(root,k,i):return root/f"{k}_{i}.npz"


def test():
    x=torch.linspace(.1,6.,60,device="cuda",dtype=torch.double)
    z=torch.linspace(.001,.08,60,device="cuda",dtype=torch.double)
    t=torch.arange(11,device="cuda",dtype=torch.double)
    l=torch.linspace(0.,4.,90,device="cuda",dtype=torch.double)
    h=.000001
    F=lambda c,g:b.temporal(c,g,l,t)
    v,dc,dg=F(x,z)
    torch.testing.assert_close(dc,(F(x+h,z)[0]-F(x-h,z)[0])/(2*h),atol=1.e-6,rtol=1.e-6)
    torch.testing.assert_close(dg,(F(x,z+h)[0]-F(x,z-h)[0])/(2*h),atol=1.e-6,rtol=1.e-6)
    torch.testing.assert_close(v[:,:,0],torch.ones_like(v[:,:,0]),atol=1.e-9,rtol=1.e-9)


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    d.b.timecheck()
    test()
    for k in d.PARTS:
        f=file(root,k,i)
        tag=f.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(f)==ar.get(tag)["sha"]
            continue
        h,q=[x[i::8].contiguous()for x in d.get(home,k,14)]
        start=m.timed()
        u,info=a.solve(h,q)
        elapsed=m.timed()
        print("dispersion",k,i,round(elapsed-start,2),flush=True)
        y,state=b.solve(h,q)
        end=m.timed()
        subset=b.solve(h[:12],q[:12,:1])[0]
        maxerr=float(((subset-y[:12,:1]).abs()/(1.+y[:12,:1].abs())).max())
        assert maxerr<.00002,maxerr
        pred=torch.cat((u,y),2)
        assert pred.shape==(len(h),2,len(NAMES),16)and pred.isfinite().all()and state.isfinite().all()
        sha=save(f,pred=pred.cpu().numpy(),phase=info.cpu().numpy(),state=state.cpu().numpy())
        ar.put(tag,dict(panel=k,slot=i,sha=sha,key=d.KEY,boundary=end-elapsed,dispersion=elapsed-start,
                    count=len(h),solo=maxerr))
        print("done",k,i,round(end-elapsed,3),flush=True)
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
        info=np.concatenate(arr).reshape(-1,len(b.FIELDS))
        for j,n in enumerate(b.FIELDS):
            vals=info[:,j]
            check.append(dict(panel=k,feature=n,low=np.quantile(vals,.1),median=np.median(vals),high=np.quantile(vals,.9)))
        print(k,*[round(z,5)for z in np.median(info,0)[:8]],flush=True)
    table(root/"runtime.csv",rows)
    table(root/"fitting.csv",check)
    ar.put(root/"sealed.json",dict(files=files,names=NAMES,input=d.KEY,runtime=ar.stamp(root/"runtime.csv"),
                fitting=ar.stamp(root/"fitting.csv"),phase=a.FIELDS,state=b.FIELDS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["runtime.csv","fitting.csv","sealed.json"],"pack287_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
