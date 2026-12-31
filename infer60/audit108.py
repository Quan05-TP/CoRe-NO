"""A separate numerical path for verifying all sealed point scores.

Use the first element as an origin and a recurrence for Helmert
contrasts. All denominators are retained, including zero denominators.
The reducers are used only for comparisons and input authentication.
"""
from pathlib import Path
import csv,sys,time,math
import numpy as np
from . import reduce108 as r,estimate108 as e,pairs108 as p
from .report69 import archive
from .registry import ar,table
s=r.s
K=np.arange(1.,16.)
H=np.sqrt(K/(1.+K))/4.


def coords(a):
    d=a-a[...,0:1]
    return (d[...,1:]-np.cumsum(d[...,:-1],axis=-1)/K)*H


def norm(x):
    return np.sqrt(np.einsum("...d,...d->...",x,x))


def measures(x):
    return np.stack([norm(coords(x)),norm(x)/4.,np.abs(x.sum(-1))/16.],-2)


def careful(x,y,magnitude):
    scale=np.maximum(abs(x),abs(y))
    delta=np.abs(x-y)
    budget=5.e-12*scale+6.e-14*magnitude
    assert np.isfinite(delta).all() and np.all(delta<=budget),(delta.max(),budget.max())
    return np.max(np.divide(delta,budget,out=np.zeros_like(delta),where=budget>0.))


def readout(home,row,doc):
    group,tag,g,n,t,sha=row
    def load(role,*args):
        return s.load(home,doc,row,role,*args)
    level=load("linear")["level"][...,18,None,None]
    spatial=load("exterior")
    shared=load("common")["pred"]
    order=doc["readers"]
    def ids(names):return [order.index(key) for key in names]
    for j,clk in enumerate(("fixed","time","early")):
        assert r.CLOCKS[j]==clk
        for k in range(8):
            a=load("last",k,clk)["pred"]
            b=load("neural",k,clk)["pred"]
            c=load("old",k,clk if clk!="early"else "fixed")["pred"]
            out=np.empty((n,t,533,16))
            out.fill(np.nan)
            out[:,:,ids(s.FIRST)]=level+shared
            out[:,:,ids(s.c.c.NAMES)]=c
            out[:,:,ids(s.neural(home))]=b
            out[:,:,ids(s.last.NAMES)]=a
            m=len(s.state.kernels.NAMES)
            out[:,:,ids(s.last.PRIOR[:m])]=level+spatial["kernel"][:,20:]
            out[:,:,ids(s.last.PRIOR[m:])]=level+spatial["edge"][:,20:]
            out[:,:,order.index("Zero")]=0.
            assert np.isfinite(out).all()
            peak=0.
            for name,twin in (("Observable","Propagate"),("NoTransfer","Replay"),
                              ("NoScale","NoScale"),("NoState","NoState")):
                left=out[:,:,order.index("H106_"+name)]
                right=out[:,:,order.index("Reuse_Chart81_"+twin)]
                if name=="Observable":np.testing.assert_array_equal(left,right)
                spread=np.max(np.abs(left-right),-1)
                value=np.maximum(np.max(abs(left),-1),np.max(abs(right),-1))
                # Equivalent centering routes can differ in roundoff.
                peak=max(peak,float(np.max(spread)/max(float(value.max()),1.e-250)))
            assert peak<1.e-10,peak
            yield j,k,out,peak


def check_public(a,y,x,k,j,key):
    den=measures(y[...,None,:]).sum(1)[...,0]
    limit=careful(den,a["den"+key],den[:,1:2])
    for start in range(0,len(x),8):
        idx=slice(start,start+8)
        diff=x[idx]-y[idx,:,None,:]
        err=measures(diff).sum(1)
        limit=max(limit,careful(err,a["num"+key][idx,k,j],err[:,1:2]))
    return limit


def check_pairs(a,y,x,k,j,idx):
    x=x[idx,0].reshape(128,2,-1,16)
    X=coords(x)
    Y=coords(y)
    z=norm(Y).sum(1)
    gap=norm(Y[:,1]-Y[:,0])
    spectra=(norm(X-Y[:,:,None]).sum(1),norm(X-Y[:,::-1,None]).sum(1),
             norm(X[:,1]-X[:,0]),norm((X[:,1]-Y[:,1,None])-(X[:,0]-Y[:,0,None])))
    true=np.stack(spectra,1)
    scale=(norm(x).sum(1)+norm(y).sum(1)[:,None])/4.
    limit=careful(true,a["num"][:,k,j,:4],scale[:,None])
    den=np.stack((z,z,z,gap),-1)
    limit=max(limit,careful(den,a["den"][:,:4],norm(y).sum(1)[:,None]))
    # Check triangle bound independently with exact signed measurements.
    assert np.all(true[:,0]+true[:,2]+1.e-12*scale>=gap[:,None])
    return limit


def one(home,key,doc,row):
    group,tag,g,n,t,sha=row
    a=r.item(home/r.RED,tag,key)
    info,y,ptr=r.verify(home,row)
    bound=dupe=0.
    visited=set()
    if group=="pairs":
        sequence=list(s.d.studies(home,group))
        idx=next(i for i,v in enumerate(sequence)if v[0]==tag)
        permutation=np.random.default_rng(92226477+idx).permutation(256)
        np.testing.assert_array_equal(permutation[ptr],np.arange(256))
    else:
        for name in ("run","cluster","alt"):
            labels=[v[name]for v in info["runs"]]
            assert all((a[name][i]==a[name][j])==(u==v) for i,u in enumerate(labels)
                       for j,v in enumerate(labels))
    for j,k,x,delta in readout(home,row,doc):
        dupe=max(dupe,delta)
        if group=="public":
            bound=max(bound,check_public(a,y,x,k,j,""))
            if ptr is not None:bound=max(bound,check_public(a,ptr,x,k,j,"64"))
        else:bound=max(bound,check_pairs(a,y,x,k,j,ptr))
        visited.add((j,k))
    assert len(visited)==24
    return dict(tag=tag,group=group,gap=g,n=n,t=t,readers=533,replicates=24,
                tolerance_fraction=bound,max_repeated_relative=dupe,
                reduction=ar.stamp(home/r.RED/(tag+".npz")))


def lane(root,home,key,i,count):
    doc=s.get(home,key)
    start=time.time()
    results=[]
    for j,row in enumerate(s.d.plans(home)):
        if j%count!=i:continue
        rec=one(home,key,doc,row)
        results.append(rec)
        print("confirmed",row[1],rec["tolerance_fraction"],round(time.time()-start,2),flush=True)
    ar.put(root/f"check{i}.json",dict(seal=key,total=count,rows=results))
    print("end",i,flush=True)

def numeric(home):
    rng=np.random.default_rng(44213)
    for shape in ((1,2,4,16),(32,9,13,16)):
        x=rng.normal(size=shape)
        for y in (x,x*1.e-25,x+1.e12,x*0.,x*1.e11):
            a=measures(y)
            b=r.lengths(y)
            assert careful(a,b,a[...,1:2,:])<1.
    names=s.names(home)
    for _ in range(3):
        y=rng.normal(size=(128,2,16))
        x=rng.normal(size=(128,2,11,16))
        m,h=r.pairnum(x,y)
        a=dict(num=m[:,None,None],den=h)
        index=rng.permutation(256)
        zz=x.reshape(256,1,11,16)[index]
        assert check_pairs(a,y,zz,0,0,np.argsort(index))<1.
        a=dict(den=r.lengths(y[...,None,:]).sum(1)[...,0],
               num=r.lengths(x-y[:,:,None]).sum(1)[:,None,None])
        check_public(a,y,x,0,0,"")
    print("verified",len(names),flush=True)


def timing(home,doc):
    out=[]
    for row in s.d.plans(home):
        group,tag,g,n,t,sha=row
        for role,k,clk in s.paths():
            file=s.d.path(home/s.c.ROOT,group,tag,role,k,clk)
            meta=file.with_suffix(".json")
            rec=doc["records"][tag]["files"][file.relative_to(home/s.c.ROOT).as_posix()]
            data=ar.get(meta)
            assert ar.stamp(meta)==rec["metadata"]
            assert ar.stamp(file)==data["digest"]==rec["digest"]
            assert data["input"]==sha and data["choice"]==s.c.LOCK
            out.append(dict(tag=tag,gap=g,group=group,histories=n,queries=n*t,
                    stage=role,lane=data["slot"],clock=clk,seconds=data["seconds"],
                    peak=data.get("peak",""),difference=data.get("difference",""),
                    metadata=rec["metadata"],digest=rec["digest"]))
    assert len(out)==s.FILES
    return out


def report(root,home,key,count):
    doc=s.get(home,key)
    result=ar.get(root/"primary.json")
    assert result["seal"]==key and result["method"]==s.MAIN
    checks=[]
    for i in range(count):
        info=ar.get(root/f"check{i}.json")
        assert info["seal"]==key and info["total"]==count
        checks+=info["rows"]
    assert len(checks)==36 and {q["tag"]for q in checks}==set(doc["records"])
    for q in checks:assert q["reduction"]==ar.stamp(home/r.RED/(q["tag"]+".npz"))
    assert sum(a["n"]*a["t"]for a in checks)==21714
    table(root/"audit.csv",sorted(checks,key=lambda t:t["tag"]))
    table(root/"ledger.csv",timing(home,doc))
    def records(k):
        with open(root/(k+".csv"))as f:return list(csv.DictReader(f))
    assert len(records("errors"))==2*3*3*9*s.READERS
    assert len(records("pairs"))==24*3*s.READERS
    assert len(records("laws"))==6*3*s.READERS
    out=records("rank")
    for k in out:
        if not math.isfinite(float(k["primary"])):continue
        assert float(k["systems"])<=float(k["best"])+1.e-12
        if k["group"]=="pool":
            j=next(u for u in out if u["group"]=="broad" and all(u[n]==k[n]
                   for n in ("clock","loss","gap","panel")))
            assert float(j["best"])<=float(k["best"])+1.e-12
    print("verified",key,max(a["tolerance_fraction"]for a in checks),flush=True)
    archive(home,root,["primary.json","audit.csv","ledger.csv","support.csv","errors.csv",
        "rank.csv","seeds.csv","gate.csv","bootstrap.csv","pairs.csv","laws.csv","strata.csv",
        "joint.csv"],"pack108_")


if __name__=="__main__":
    job,home,*args=sys.argv[1:]
    if job=="trial":numeric(Path(home))
    elif len(args)==3:lane(Path(job),Path(home),args[0],*map(int,args[1:]))
    else:
        assert len(args)==2
        report(Path(job),Path(home),args[0],int(args[1]))
