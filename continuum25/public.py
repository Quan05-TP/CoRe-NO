"""Open exterior-panel references after committing the predictions.

For storage and transfer, only one 4-time 4-by-10 strip per window
is needed. Preserve the panel chronology and the physical units of
the projected increments. No access by any model or selection routine.
"""
from pathlib import Path
import sys,json
import numpy as np
from . import seal,roster as R
H,I,E=R.H,R.I,R.E
CATALOG="339f4429931cb4cbe6a195ee804f13591cd91130967229202da30b86d2f79dd9"


def manifests(root):
    book=R.locked(root/"contracts"/"catalog.json",CATALOG)
    aux=R.locked(root/"extra"/"collision.json",H.B.EXTRA)
    aux2=R.locked(root/"scatter"/"scatter.json",E.EXTRA)
    assert book["seed"]==42987421 and aux["seed"]==280907 and aux2["seed"]==23247173
    assert aux["origins"]==23
    items=book["items"]+[["Collision",j,None,g["input"],g["response"]]
                         for j,g in enumerate(aux["proof"])]+aux2["items"]
    assert len(items)==1276
    return items,aux,aux2


def audit(root,load=False):
    items,aux,aux2=manifests(root)
    group=[]
    labels=[]
    units=[]
    results=[]
    porous=[]
    conditions=[]
    for f,i,tag,inp,digest in items:
        folder=root/"sealed"/f
        a=folder/"proof"/f"{i}.json"
        q=json.loads(a.read_bytes())
        if tag is None:
            assert f=="Collision"and q==aux["proof"][i]
            assert q["index"]==i
        else:
            assert H.checksum(a)==tag
        assert (q["input"],q["response"])==(inp,digest)
        b=folder/"cache"/f"{i}.npz"
        p=folder/"reference"/f"{i}.npz"
        assert H.checksum(b)==inp and H.checksum(p)==digest
        if f=="Porous":
            conditions.append(q['condition'])
            porous.append((q["ra"],q["length"]))
        name=str(i)
        if f=="Collision":
            name=q["origin"]
        if f in (*R.PANELS[:2],*R.PANELS[-2:]):
            name=q["initial"]
        if f in R.PANELS[-2:]:
            j=R.PANELS[-2:].index(f)
            assert aux2["origins"][j*100+i]==name
        n={"Collision":3,"FilterDNS":536}.get(f,1)
        if load:
            with np.load(p,allow_pickle=False)as z:
                assert set(z.files)=={"delta"}
                y=z["delta"]
            # The PDEGym exporter stores one unbatched window per file.
            # Preserve every value, order and dtype. Require the audited
            # exact shape for these two sources only.
            if f in ("Wave-Layer","Wave-Gauss"):
                assert n==1 and y.shape==(6,10,10)
                y=y[None]
            assert y.shape==(n,6,10,10)and y.dtype==np.float32 and np.isfinite(y).all()
            u=y[:,-4:,3:7,:].reshape(n,160)
            assert np.array_equal(R.core(u),y[:,-1,3:7,3:7].reshape(n,16))
            results.append(np.ascontiguousarray(u))
        labels.extend([f]*n)
        group.extend([name]*n)
    assert len(labels)==H.FULL
    for f,s in R.CUT.items():
        assert set(labels[s])=={f}
        _,idx=np.unique(group[s],return_inverse=True)
        units.extend(idx.tolist())
        if f in R.PANELS[:2]:
            assert len(np.unique(idx))==480
        if f=="Collision":
            assert len(np.unique(idx))==23 and (np.bincount(idx)==3).all()
    # Three permeability ranges share Ra=5000 and length=.0348.
    assert len(conditions)==len(set(conditions))==92
    assert len(set(porous))==90
    return np.array(units),np.array(porous),np.concatenate(results)if load else None


def release(root,stop,pin):
    record=seal.check(pin,R.locked(stop,pin))
    from . import local_predictions as L
    assert json.loads(json.dumps(L.census(root)))==R.locked(R.SRC/"local.json",record["local"])
    for m in H.MODES:
        x=E.inputs(root,root/"deployment25",m,R.CLOSED)
        assert record["observations"][m]==I.tag(x)
    units,params,y=audit(root,True)
    file=root/"scoring"/"public.npz"
    if not file.exists():
        H.dump(file,pin=pin,groups=units,porous=params,y=y)
    with np.load(file,allow_pickle=False)as z:
        assert str(z["pin"])==pin
        assert all(np.array_equal(z[k],v)for k,v in (("groups",units),("porous",params),("y",y)))
    print(pin,H.checksum(file),file.stat().st_size,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="audit":
        a,b,_=audit(Path(sys.argv[2]))
        print([len(np.unique(a[s]))for s in R.CUT.values()],b.shape)
    elif sys.argv[1]=="release":
        release(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
