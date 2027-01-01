"""H289 compact inverse fits. Generate predictions from exterior only."""
from pathlib import Path
import torch,numpy as np,sys
from . import sources289 as a,predict287 as b
from .registry import ar,save,table,SLOTS
from .report69 import archive
STAGE="pred289a"
NAMES=tuple("Source_"+k for k in a.NAMES)
m=b.m
d=b.d
file=b.file


def test():
    device="cuda"
    v=torch.tensor([[3.3,.002,17.,22.,3.7,.92,42.,27.,4.2,.8]],device=device,dtype=torch.double)
    t=torch.arange(1.,11.,device=device,dtype=torch.double)
    xy=a.g.coords(device)[3]
    for edge in a.g.EDGES:
        x,G=a.render(v,edge,t,xy,True)
        eps=.000001
        step=eps*torch.eye(v.size(1),device=device,dtype=x.dtype)
        val=lambda p:a.render(p,edge,t,xy)
        delta=(val(v+step)-val(v-step))/(2.*eps)
        torch.testing.assert_close(delta,G[0],atol=.00001,rtol=.00001)
        z=a.opening(x,edge,v[:,0],v[:,1])
        f=a.compute(v)[0]
        torch.testing.assert_close((x*x).sum(),(f*z).sum(),atol=1.e-9,rtol=1.e-10)
    print("jacobian adjoint ok",flush=True)


def model(h,q):
    pack=[]
    for u,v in zip(h.split(16),q.split(16)):
        take=torch.arange(16,device=h.device).clamp_max(len(u)-1)
        params=a.speed(u[take])
        values=a.run(u[take],v[take],params)
        pack.append(tuple(b[:len(u)]for b in (*values,params)))
    return tuple(torch.cat(v)for v in zip(*pack))


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    d.b.timecheck()
    test()
    for k in d.PARTS[::-1]:
        f=file(root,k,i)
        tag=f.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(f)==ar.get(tag)["sha"]
            continue
        h,q=[x[i::8].contiguous()for x in d.get(home,k,14)]
        start=m.timed()
        v,t,y,z,params=model(h,q)
        elapsed=m.timed()-start
        assert v.shape==(len(h),2,len(NAMES),16)
        assert all(x.isfinite().all()for x in (v,t,y,z,params))
        delta=0.
        if k==d.PARTS[-1]:
            for j in range(2):
                alt,aux=a.softpick(y[:,j:j+1],z[:,j:j+1],
                    z[:,j:j+1,:,0]+z[:,j:j+1,:,1]+.00001*z[:,j:j+1,:,6])
                delta=max(delta,float((alt-v[:,j:j+1,0]).abs().amax()))
                assert delta<1.e-8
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
    ar.put(root/"sealed.json",dict(files=files,names=NAMES,input=d.KEY,runtime=ar.stamp(root/"runtime.csv"),
                fitting=ar.stamp(root/"fitting.csv"),state=a.FIELDS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["runtime.csv","fitting.csv","sealed.json"],"pack289_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
