"""Independent CPU verification by Helmert contrasts and layout indicators."""
import sys
from pathlib import Path
import numpy as np
from . import book70 as b, audit69 as prior
from .audit69 import TOL,direct,compare
from .book70 import ar,READERS,ACTIONS,table


def verify(ref,test,panel,predict,y,a,m,starts):
    """Retain the original result. Never loosen the test for a contender.

    Only the shuffled-history stress control on the old Scatter split can
    receive an additional scale audit. Keep that field in all rankings and
    report its *failed* original test alongside a higher precision check.
    """
    extra=dict(raw_unit=0.,raw_score=0.,original=1,scale_points=0,
               cpu_rel=0.,gpu_rel=0.,ratio_max=0.,ratio_min=0.,eps=0.)
    try:
        match=compare(ref,test)
        return dict(match,**dict(extra,raw_unit=match["max_unit"],raw_score=match["max_score"]))
    except ArithmeticError:
        if panel!="Scatter":raise
    j=READERS.index("DropPair")
    def other(v):
        return dict(v,grid=np.delete(v["grid"],j,1))
    ordinary=compare(other(ref),other(test))
    first,second=(v["grid"][:,j]for v in (ref,test))
    assert first.shape==second.shape==(len(starts),len(ACTIONS),2)
    real=np.longdouble
    assert np.finfo(real).nmant>=63
    # A third path independent of both torch centering and the Helmert
    # contrasts: sum_{i<j}(x_i-x_j)^2 = d * ||x - mean x||_2^2.
    x=np.stack([predict(q)[:,j]for q in range(6)],1).astype(real)-y.astype(real)[:,None]
    i,k=np.triu_indices(16,1)
    c=np.sqrt(np.square(x[...,i]-x[...,k]).sum(-1))/16
    full=np.sqrt(np.square(x).mean(-1))
    value=np.stack([c,full],-1)[np.arange(len(a))[:,None],a]
    exact=np.add.reduceat(value,starts,axis=0)
    den=test["target"].sum(0).astype(real)
    assert (den>0.).all()and np.isfinite(exact).all()
    scale=np.maximum(den,exact)
    raw=(first-second)/den
    peak=exact.sum(0)/den
    def check(v):
        delta=np.abs(v.astype(real)-exact)
        return float(max((delta/scale).max(),(delta.sum(0)/np.maximum(den,exact.sum(0))).max()))
    lo,hi=check(first),check(second)
    # Much stricter than the original threshold in relative units. This
    # check cannot rescue primary comparisons or replace their tolerance.
    eps=128*np.finfo(float).eps
    if max(lo,hi)>eps or peak.max()<=1.e8:raise ArithmeticError((lo,hi,peak.max()))
    return dict(ordinary,raw_unit=float(np.abs(raw).max()),raw_score=float(np.abs(raw.sum(0)).max()),
         original=0,scale_points=len(ACTIONS),
         cpu_rel=lo,gpu_rel=hi,ratio_max=float(peak.max()),ratio_min=float(peak.min()),eps=float(eps))


def run(home,dest,slot,key):
    proof=b.registered(home,key,b.FORECAST)
    order=b.registered(home,proof["parent"],b.PURCHASE)
    previous,doc,receipt,old=b.past.sealed(home,b.OLD)
    inv=b.identities(home)
    r=home/b.RED/str(slot)
    check=ar.get(r/"proof.json")
    assert check["seal"]==key and check["slot"]==slot
    rows=[]
    for p,g in b.PLANS:
        y=b.arrays(home,inv,p,g,"answer").reshape(-1,16)
        code=b.name(p,g)
        m=b.STEPS[p]
        starts=np.arange(0,len(y),b.HOLES[p]*m)
        assert len(starts)==b.RUNS[p]
        for t in b.TICKS:
            name=t+code
            current=b.load(home,proof,slot,t,p,g)["field"]
            picks=b.load(home,order,slot,t,p,g)["choice"]
            assert (picks[:,b.FIXED]==np.arange(6)).all()
            if p in b.FRESH:
                def predict(a):return current[:,a]
            else:
                linear,s=prior.inputs(home,inv["prior"],doc,code)
                fields=dict(linear)
                for k in prior.TRAINED:
                    sha=doc["entries"][f"{slot}/{t}/{k}/{code}"]
                    z=ar.load(home/prior.FORE/t/str(slot)/k/(code+".npz"),sha)
                    fields[k]=z.pop("pred")
                    if k==prior.PRIMARY:z.pop("audit")
                    fields.update(z)
                assert set(fields)==set(prior.MODEL)
                prev=ar.load(home/b.past.FORECAST/str(slot)/(name+".npz"),
                     previous["fields"][f"{slot}/{t}/{code}"])["field"]
                aux=ar.load(home/prior.FORE/"historical"/t/str(slot)/(code+".npz"),
                            doc["history"][f"{slot}/{t}/{code}"])["raw"]
                def predict(a):
                    v=np.stack([fields[k][:,a]for k in prior.MODEL],axis=1)*s[:,a,None,None]
                    return np.concatenate((current[:,a],prev[:,a],aux[:,a],v),1)
            ref=direct(predict,y,picks,starts,m,READERS,ACTIONS)
            test=ar.load(r/(name+".npz"),check["files"][name])
            q=verify(ref,test,p,predict,y,picks,m,starts)
            rows.append(dict(slot=slot,clock=t,panel=p,gap=g,units=len(starts),**q))
            print("complete",slot,name,q["max_score"],flush=True)
            del ref,test,predict,current
            if p not in b.FRESH:del prev,aux,fields
    assert len(rows)==32
    f=dest/(str(slot)+".csv")
    table(f,rows)
    ar.put(f.with_suffix(".json"),dict(slot=slot,seal=key,sha=ar.stamp(f),
          proof=ar.stamp(r/"proof.json"),points=sum(q["points"]for q in rows),scaled=sum(q["scale_points"]for q in rows),
          maximum=max(max(q["max_unit"],q["max_score"])for q in rows)))
    print("end",slot,flush=True)


if __name__=="__main__":
    task,i,root,key=sys.argv[1:]
    assert task==b.AUDIT
    run(Path(root),Path(root)/task,int(i),key)
