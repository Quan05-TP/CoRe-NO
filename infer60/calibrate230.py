"""H230. Fresh independent calibration trajectories.

Make every method's interval on held-out simulations. All eight slots use
the same ordered calibration pool and the same cluster-level score.
"""
import torch,numpy as np,sys
from pathlib import Path
from . import simulate193 as s,simulate204 as v,stabilize230 as alt,bank228 as b
from . import predict201 as p,predict203 as c,predict209 as k,predict215 as w,predict223 as t,predict226 as m
from .registry import ar,table,save
from .report69 import archive
from . import report150 as rep
STAGE="cal230a"
SEED=36957812
FAMILIES=("source","broad","coarse")


def inputs(i,kind):
    # Rolling assignment for broad and smooth process families. Do not
    # present identical inputs with two conflicting interventions to training.
    if kind=="source":
        j=i%7
        u,law,age=s.parameters(j,16,SEED+891*i)
        got=[s.gather(s.evolve(x,a,j),t0)for x,a,t0 in zip(u.split(8),law.split(8),age.split(8))]
    elif kind=="broad":
        j=(i+2)%8
        x,beta,age=v.parameters(j,16,SEED+12475+997*i)
        sub=(2,5,14,4,2,14,6,18)[j]
        got=[s.gather(v.evolve(x,a,j,sub),t0)for x,a,t0 in zip(x.split(8),beta.split(8),age.split(8))]
    else:
        h,q,y,age,law=alt.cases(i+170,8)
        return h,q,y,64
    h,q,y=[torch.cat(v0)for v0 in zip(*got)]
    return h,q,y,128


def bank(h,q,n):
    errors=[]
    x={}
    for name,mod in (("nonlinear",None),("analytic",c),("kernel",k),("oblique",t),("spectral",m),("base",w),("fine",w)):
        if name in ("base","fine"):z,info,ok=w.solo(h,q,n,name,errors)
        elif name=="nonlinear":z,info,ok=p.safe(p.engine.solve,h,q,n,errors)
        else:z,info,ok=mod.safe(h,q,n,errors)
        x[name]=dict(pred=z,info=info,valid=ok)
    if n==128:
        z,a,u,r,ok=p.prev.safe(h,q,errors,0)
        x["frozen"]=dict(pred=z,narrow=a,wide=u,weight=r,valid=ok)
    return x,errors


def file(root,i,kind):return root/f"{kind}{i}.npz" if kind!="coarse"else root/f"upwind{i}.npz"


@torch.no_grad()
def run(root,home,i):
    p.b.timecheck()
    for name in FAMILIES:
        out=file(root,i,name)
        if out.with_suffix(".json").exists():continue
        tick=lambda:p.b.clock("cuda")
        if name=="coarse":
            check=alt.check(i)
            print("check",check,flush=True)
            ar.put(root/f"check{i}.json",check)
        t0=tick()
        h,q,y,n=inputs(i,name)
        t1=tick()
        assert y.isfinite().all()
        x,err=bank(h,q,n)
        part,extra=b.build(q,x)
        t2=tick()
        obj={f"var{k0}":a for k0,a in enumerate(part)}
        obj.update(extra)
        obj["y"]=y.flatten(0,1)
        dh=save(out,**{k0:v0.cpu().numpy()for k0,v0 in obj.items()})
        row=dict(slot=i,name=name,grid=n,seed=SEED,records=len(h),failed=len(err),sha=dh,sim=t1-t0,bank=t2-t1)
        ar.put(out.with_suffix(".json"),row)
        print(row,flush=True)
    print("end",i,flush=True)


def seal(root,home):
    rows=[]
    for i in range(8):
        for name in FAMILIES:
            f=file(root,i,name)
            item=ar.get(f.with_suffix(".json"))
            assert item["sha"]==ar.stamp(f)and item["slot"]==i and item["name"]==name
            assert item["records"]==(8 if name=="coarse"else 16)
            rows.append(item)
    table(root/"cost.csv",rows)
    print("pool",ar.stamp(root/"cost.csv"),"fail",sum(v["failed"]for v in rows))
    table(root/"stability.csv",[ar.get(root/f"check{i}.json")for i in range(8)])
    archive(home,root,["cost.csv","stability.csv"],"pack230_")


def data(home,lock):
    check=home/STAGE/"cost.csv"
    assert ar.stamp(check)==lock
    records=rep.read(check)
    assert len(records)==24
    parts=[]
    for row in records:
        f=file(home/STAGE,int(row["slot"]),row["name"])
        parts.append(ar.load(f,row["sha"]))
    x={k0:torch.as_tensor(np.concatenate([v[k0]for v in parts]),device="cuda")for k0 in parts[0]}
    y=x.pop("y")
    assert len(y)==640
    return tuple(x.pop("var"+str(j))for j in range(5)),y,x


if __name__=="__main__":
    root,home,i=sys.argv[1:]
    assert root==STAGE
    if i=="summary":seal(Path(root),Path(home))
    else:run(Path(root),Path(home),int(i))
