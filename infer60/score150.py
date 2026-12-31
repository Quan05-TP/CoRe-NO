"""Score against sealed H140 outcomes on cluster. An independent Helmert check
is required on every array before the experiment can enter the bootstrap.
"""
from pathlib import Path
import torch,numpy as np,csv,sys,time
from . import fore149 as f
from .registry import ar,save,table,SLOTS

PANELS=f.b.PARTS
ROWS=tuple(f.common.plans())
PRIMARY=f.MAIN
GAPS=f.b.GAPS
CLOCKS=f.b.CLOCKS
STATS=("shape","full")
STAGE="score150a"
INPUT="release140a"
NAMES=f.t.RECORDS


def norms(x):return np.linalg.norm(x,axis=-1)/4.


def center(x):return x-x.mean(-1,keepdims=True)


def load(home,key):
    root=home/f.STAGE
    p=root/"sealed.json"
    assert ar.stamp(p)==key
    doc=ar.get(p)
    assert doc["history"]==f.b.NEW and doc["method"]==PRIMARY
    assert doc["teachers"]=={str(k):v for k,v in f.KEYS.items()}
    assert doc["selection"]==f.clocks(home)
    assert len(doc["predictions"])==128
    return doc


def response(home,p,g):
    root=home/INPUT
    assert ar.stamp(root/"inventory.json")==f.b.NEW
    inv=ar.get(root/"inventory.json")[p]
    meta=root/"metadata"/(p+".json")
    assert ar.stamp(meta)==inv["record"]
    book=ar.get(meta)
    key=book["meta"][str(g)]["answer"]
    z=ar.load(root/"answer"/f"{p}{g}.npz",key)["z"]
    assert z.dtype==np.float64 and z.shape==(inv["n"],inv["t"],16)
    assert np.isfinite(z).all()
    records=book["runs"]
    assert len(records)==inv["n"]==len({r["run"]for r in records})
    assert len({r["cluster"]for r in records})==len(records)
    assert all(len(r["ticks"])==inv["t"]for r in records)
    return z


def inputs(home,doc,p,g,i,clk):
    file=f.out(home/f.STAGE,p,g,clk,i)
    d=doc["predictions"][file.name]
    note=file.with_suffix(".json")
    assert ar.stamp(note)==d["metadata"]
    tag=ar.get(note)
    assert tag["identity"]==f.identity(i,p,g,clk,doc["selection"])
    assert tag["names"]==doc["names"]and tag["sha"]==d["sha"]
    x=ar.load(file,d["sha"])
    v,r,l=(x[k]for k in ("pred","info","level"))
    assert v.dtype==r.dtype==l.dtype==np.float64
    assert v.shape==tuple(tag["shape"])and v.shape[:2]==l.shape==r.shape[:2]
    assert r.shape[2]==len(NAMES)
    assert max(np.max(np.abs(v.mean(-1)))/(np.max(np.abs(v))+1.e-40),0.)<1.e-10
    assert all(np.isfinite(k).all()for k in (v,r,l))
    return v,r,l


def diagnostic(names,v,info,truth,group):
    y=center(truth)
    def get(k):return center(v[:,:,names.index(k)])
    a=get(f.BASE)
    method=get(PRIMARY)
    raw=get(f.RAW)
    ref=get(f.H)
    err=lambda x:norms(x-y)
    den=norms(y).sum()
    one=err(a)-err(method)
    weights=info[...,NAMES.index("deployed")]
    d=raw-a
    reconstructed=a+weights[...,None]*d
    np.testing.assert_allclose(method,reconstructed,rtol=5.e-8,atol=1.e-10)
    # Per-record directional opportunities. These use labels only after
    # the forecast commitment. No oracle is a predictive competitor.
    def proj(base,vec,cap=None):
        diff=y-base
        denom=(vec**2).sum(-1)
        alpha=np.divide((diff*vec).sum(-1),denom,out=np.zeros_like(denom),where=denom>0)
        if cap is not None:alpha=alpha.clip(*cap)
        return base+alpha[...,None]*vec
    opt=proj(a,d,(0.,1.25))
    anchor=proj(a*0.,a)
    h53=proj(ref*0.,ref)
    changed=weights>0.
    return dict(**group,score=err(method).sum()/den,anchor=err(a).sum()/den,
                raw=err(raw).sum()/den,h53=err(ref).sum()/den,active=changed.mean(),
                improve=(changed&(one>0)).mean(),hurt=(changed&(one<0)).mean(),
                benefit=one.sum()/den,displacement=norms(a-method).sum()/den,
                sign_flip=norms(method-get("Trans_Flip145")).sum()/den,
                time_reverse=norms(method-get("Trans_Reverse145")).sum()/den,
                permutation=norms(method-get("Trans_Scramble145")).sum()/den,
                gain_if_optimal=err(a).sum()/den-err(opt).sum()/den,
                line_oracle=err(opt).sum()/den,anchor_oracle=err(anchor).sum()/den,
                prior_oracle=err(h53).sum()/den,
                **{"mean_"+k:info[...,j].mean() for j,k in enumerate(NAMES)})


def independent(v,y,level):
    # Contrasts from orthonormal Helmert columns. Work in a small
    # record block and form the constant column independently.
    p=np.zeros((16,16))
    for j in range(1,16):
        p[:j,j-1]=1./np.sqrt(j*(j+1))
        p[j,j-1]=-j/np.sqrt(j*(j+1))
    p[:,15]=.25
    np.testing.assert_allclose(p.T@p,np.eye(16),atol=1.e-14)
    a=np.matmul(y,p)
    b=np.matmul(v,p)
    sq=np.square(b[...,:15]-a[:,:,None,:15]).sum(-1)
    raw=sq+np.square(4.*level[:,:,None]-a[:,:,None,15])
    d=np.square(a).cumsum(-1)
    return np.stack([np.sqrt(w).sum(1)*.25 for w in (sq,raw)]),np.stack(
            [np.sqrt(d[...,j]).sum(1)*.25 for j in (-2,-1)])


def compute(v,truth,l):
    values=[]
    denominators=[]
    error=0.
    for s in range(0,len(v),64):
        a,z,w=v[s:s+64],truth[s:s+64],l[s:s+64]
        y=center(z)
        diff=center(a)-y[:,:,None]
        full=center(a)+w[...,None,None]-z[:,:,None]
        num=np.stack([norms(x).sum(1)for x in (diff,full)])
        den=np.stack([norms(x).sum(1)for x in (y,z)])
        check,mass=independent(a,z,w)
        scale=max(norms(z).max(),norms(a).max(),abs(w).max(),1.e-30)*z.shape[1]
        frac=max(abs(num-check).max(),abs(den-mass).max())/scale
        assert frac<2.e-11,frac
        error=max(error,frac)
        values.append(num)
        denominators.append(den)
    return np.concatenate(values,1),np.concatenate(denominators,1),error


def run(root,home,key,index):
    doc=load(home,key)
    names=doc["names"]
    p,g=ROWS[index]
    truth=response(home,p,g)
    population=dict(panel=p,gap=g,records=len(truth),requests=truth.size//16,
                zero_shape=(norms(center(truth))==0).sum(),zero_full=(norms(truth)==0).sum())
    rows=[]
    tests=[]
    diag=[]
    cube=[]
    base=None
    for clk in CLOCKS:
        series=[]
        for i in SLOTS:
            tag=dict(panel=p,gap=g,clock=clk,slot=i)
            v,info,level=inputs(home,doc,p,g,i,clk)
            a,d,e=compute(v,truth,level)
            if base is None:base=d
            np.testing.assert_array_equal(base,d)
            if d.sum(1).min()<=0.:
                raise ArithmeticError(("undefined metric",p,g,d.sum(1)))
            diag.append(diagnostic(names,v,info,truth,tag))
            tests.append(dict(**tag,units=e,limit=2.e-11,files=1,methods=len(names)))
            series.append(a)
            for mode,values in zip(STATS,a.sum(1)/d.sum(1)[:,None]):
                rows.extend(dict(**tag,metric=mode,method=k,error=v)for k,v in zip(names,values))
        cube.append(np.stack(series))
        avg=np.mean(series,0)[0].sum(0)/base[0].sum()
        print(p,g,clk,round(avg[names.index(PRIMARY)],7),
                  names[avg.argmin()],round(avg.min(),7),flush=True)
    prefix=f"slot{index}"
    table(root/(prefix+"scores.csv"),rows)
    table(root/(prefix+"check.csv"),tests)
    table(root/(prefix+"diag.csv"),diag)
    table(root/(prefix+"count.csv"),[population])
    result=save(root/(prefix+".npz"),cube=np.stack(cube),base=base)
    ar.put(root/(prefix+".json"),dict(forecast=key,panel=p,gap=g,sha=result,
          records={k:ar.stamp(root/(prefix+k+".csv"))for k in ("scores","check","diag","count")}))
    print("end",index,len(rows),flush=True)


if __name__=="__main__":
    folder,path,key,index,*jobs=sys.argv[1:]
    assert folder==STAGE
    torch.set_num_threads(1)
    run(Path(folder),Path(path),key,int(index))
