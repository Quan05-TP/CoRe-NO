"""H337. Check two conditional inequalities on each released target; never refit."""
from pathlib import Path
import torch,numpy as np,sys
from . import score335 as s,condition314 as u
from .registry import ar,table
from .report69 import archive
f=s.f
STAGE="audit337a"
def rec(x):
    return float(x.double().mean()) if x.numel() else None

def report(Y,P,sc,alpha,meta,key):
    A=P[:,:,6]
    r=A-Y
    a=s.contrast(r)
    cols=[]
    base=s.contrast(Y).norm(dim=-1)
    choices=alpha[:,:,11]
    active=choices.sum(-1)>0
    assert torch.equal(active,sc[:,:,11,2]>0)
    for name in ["Profile","Unit","Pullback",*("via_"+x for x in f.g.CAND)]:
        i={"Profile":6,"Unit":13}.get(name,51)
        mask=active&(choices[...,f.g.CAND.index(name[4:])]>0)if name.startswith("via_")else torch.ones_like(active)
        if not mask.any():continue
        e=P[:,:,i]-Y
        c=s.contrast(e)
        rr=r if i==13 else a
        cc=e if i==13 else c
        gb=meta[:,:,13,-1]if i==13 else sc[:,:,11,4]if i==51 else torch.zeros_like(base)
        step=cc-rr
        gain=((rr-cc)*(rr+cc)).sum(-1)
        tol=(rr.square()+cc.square()+step.square()).sum(-1)*1.e-9
        selected=step.norm(dim=-1)>1.e-10*A.norm(dim=-1)
        if i==51:selected=sc[:,:,11,0]>.5
        cmask=selected&mask
        cond=gb>tol
        raw=r.norm(dim=-1)-e.norm(dim=-1)
        d=a.norm(dim=-1)-c.norm(dim=-1)
        # Probe the exact observed alignment margin in the signed condition.
        act=mask&cond
        margin=(gain-gb)/step.square().sum(-1).clamp_min(1.e-30)
        cols.append(dict(**key,arm=name,n=int(mask.sum()),moves=int(cmask.sum()),positive=int(act.sum()),
             shape=float(c.norm(dim=-1)[mask].sum()/base[mask].sum()),
             raw=float(e.norm(dim=-1)[mask].sum()/Y.norm(dim=-1)[mask].sum()),
             bound=rec(gb[mask]),squared_gain=rec(gain[mask]),below=int(((gain+tol<gb)&act).sum()),
             q50_margin=float(margin[act].median())if act.any()else None,
             shape_better=int(((d>1.e-12*base)&cmask).sum()),shape_worse=int(((d< -1.e-12*base)&cmask).sum()),
             raw_better=int(((raw>1.e-12*Y.norm(dim=-1))&cmask).sum()),raw_worse=int(((raw< -1.e-12*Y.norm(dim=-1))&cmask).sum()),
             abs_shape_gain=float(d[mask].sum()/base.sum()),abs_raw_gain=float(raw[mask].sum()/Y.norm(dim=-1).sum())))
    return cols


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    S,records,names,doc=s.verify(home)
    k=i%2
    name,version=f.r.JOBS[i]
    key=dict(panel=name,version=version)
    assert name==s.PANELS[k]and f.r.t.HYPOS[i//2]==version
    Y=s.truth(home,k)
    P=s.capture(home,k,4+i//2,S,doc)
    pr,meta,clock,X,Q=f.g.load(home,i)
    pred,sc,alpha=f.g.decide(pr,meta,clock,X,Q)
    torch.testing.assert_close(pr,P[:,:,:40])
    torch.testing.assert_close(pred,P[:,:,40:])
    rows=report(Y,P,sc,alpha,meta,key)
    _,z=f.l.read(home,314,i)
    known=s.gpu(z["all"])[:,:2]
    R=s.gpu(z["radii"])[:,:2]
    E=s.gpu(z["energy"])
    g=s.contrast(Y-known).norm(dim=-1)
    y=s.contrast(Y).norm(dim=-1)
    assert g.shape==R.shape==y.shape and E.ndim==1 and (R>=0).all()
    feasible=(E<=u.BUDGET**2)[:,None].expand_as(g)
    cover=(g<=R)
    ellipsoid=dict(**key,n=g.numel(),feasible=int(feasible.sum()),covered=int((feasible&cover).sum()),
        width=rec(R[feasible]/y[feasible]),error=rec(g[feasible]/y[feasible]),
        median_width=float((R[feasible]/y[feasible]).median())if feasible.any()else None,
        simultaneous=int(((cover&feasible).all(1)).sum()),identical=int((s.gpu(z["pred"])[:,:,0]==s.gpu(z["pred"])[:,:,-1]).all(-1).sum()))
    ar.put(root/f"{i}.json",dict(arm=rows,ball=ellipsoid,source=s.LOCK))
    print(rows[2],ellipsoid,flush=True)
    print("end",i,flush=True)


def seal(root,home):
    arm=[];ball=[]
    for i in range(8):
        m=ar.get(root/f"{i}.json")
        assert m["source"]==s.LOCK
        arm+=m["arm"];ball.append(m["ball"])
    rows={"arms.csv":arm,"ball.csv":ball}
    for k,d in rows.items():table(root/k,d)
    for r in arm:
        if r["version"]=="inner"and r["arm"]in ("Unit","Pullback"):
            print(*(r[k]for k in ("panel","arm","moves","positive","below","bound","squared_gain","shape_better","shape_worse","raw_better","raw_worse")))
    for r in ball:
        if r["version"]=="inner":print(r)
    ar.put(root/"sealed.json",dict(source=s.LOCK,outputs={k:ar.stamp(root/k)for k in rows}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*rows,"sealed.json"],"pack337_")

if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
