"""H280. Inspect fitted parameters separately from patch recovery.

H278 controlled regimes are development data. Each row of every panel
stays on the supercomputer. H275 is intentionally outside this test.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import dispersion280 as d,lab278 as b
from .registry import ar,save,table,SLOTS
from .report69 import archive
ROOT="study280a"
INPUT="57cf0a113e4e20d7b8293412256518ba786e9da66eef3eff2179a83b735b7103"
NAMES=(*d.NAMES,"Original","Weak","KnownBoth")


def file(root,i,j):return root/f"{b.PANELS[j]}_{i}.npz"


def load(home,i,j):
    f=home/b.STAGE
    assert ar.stamp(f/"sealed.json")==INPUT
    path=b.file(f,i,j)
    doc=ar.get(f/"sealed.json")["files"][path.name]
    data=ar.load(path,doc["sha"])
    return {k:torch.as_tensor(v,device="cuda")for k,v in data.items()}


@torch.no_grad()
def run(root,home,i):
    b.sim.p.b.timecheck()
    tick=lambda:b.sim.p.b.clock("cuda")
    for j,k in enumerate(b.PANELS):
        path=file(root,i,j)
        tag=path.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(path)==ar.get(tag)["sha"]
            continue
        x=load(home,i,j)
        h,q,y=[x[key]for key in ("h","q","y")]
        before=tick()
        v,info=d.solve(h,q)
        sec=tick()-before
        assert v.isfinite().all()and info.isfinite().all()
        if j==0:
            alt=d.solve(h[:16],q[:16,:1])[0]
            torch.testing.assert_close(alt,v[:16,:1],atol=1.e-6,rtol=1.e-5)
        err=torch.cat([(v-y[:,:,None]).norm(dim=3),x["error"][:,:,[0,3,-1]]],2)
        true=x["measure"][:,:,[5,6,4]]
        sha=save(path,err=err.cpu().numpy(),base=x["base"].cpu().numpy(),
            actual=true.cpu().numpy(),info=info.cpu().numpy())
        ar.put(tag,dict(sha=sha,slot=i,panel=k,seconds=sec))
        print("done",i,k,round(sec,3),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    rows=[]
    files={}
    for j,k in enumerate(b.PANELS):
        pool=[]
        for i in SLOTS:
            fn=file(root,i,j)
            meta=ar.get(fn.with_suffix(".json"))
            assert (meta["slot"],meta["panel"])==(i,k)
            pool.append(ar.load(fn,meta["sha"]))
            files[fn.name]=meta
        data={key:np.concatenate([x[key]for x in pool])for key in pool[0]}
        truth=data["actual"]
        a=data["info"]
        speed=a[...,5 if j<6 else 6]
        rel=abs(speed/truth[...,0]-1.)
        age=abs(a[...,1]-truth[...,1])
        mass=abs(a[...,4]-truth[...,2])
        freq=np.linspace(.11,.56,10)
        w=lambda p,q,r:np.sqrt(p[...,None]**2+(q[...,None]*freq)**2+(r[...,None]*freq**2)**2)
        u=w(*[a[...,i]for i in (4,5,6)])
        v=w(truth[...,2],truth[...,0]*(j<6),truth[...,0]*(j>=6))
        ferr=np.linalg.norm(u-v,axis=2)/np.linalg.norm(v,axis=2)
        for z,name in enumerate(NAMES):
            err=data["err"][:,:,z]
            base=data["base"]
            rows.append(dict(panel=k,method=name,count=len(a),ratio=err.sum()/base.sum(),
               better=(err<base).mean(),speed10=(rel<.10).mean(),rate_median=np.median(rel),
               time_hit=(age==0).mean(),time_mae=age.mean(),mass_mae=mass.mean(),
               freq10=(ferr<.1).mean(),freq_median=np.median(ferr),model_correct=(a[...,9]==(0 if j<4 else 1 if j<6 else 2)).mean(),
               band=np.median(a[...,7]),residual=np.median(a[...,0])))
        print(k,*[round(x,5)for x in (rows[-len(NAMES)]["ratio"],rows[-len(NAMES)+1]["ratio"],
                 rows[-2]["ratio"],rows[-1]["ratio"],np.median(ferr),(age==0).mean())])
    table(root/"metrics.csv",rows)
    ar.put(root/"sealed.json",dict(files=files,input=INPUT,methods=NAMES,fields=d.FIELDS,metrics=ar.stamp(root/"metrics.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["metrics.csv","sealed.json"],"pack280_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==ROOT
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
