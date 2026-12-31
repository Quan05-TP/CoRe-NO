"""Cluster-only instrument extraction and exact-overlap checks, PDE-OBS."""
from pathlib import Path
import sys,torch,h5py,itertools,json
from collections import Counter
import numpy as np
from . import fetch175 as data,short170 as m,common146 as c,bases154 as older,bases166 as newer,bases171 as first
from .registry import ar,table,save
from .report69 import archive
GAPS=(14,)
D=(13,14)
ROOT="release175a"


def packet(z,g):
    coord,unique,idx,inv=m.layout(g)
    address=m.l.array(g)[0]
    target=m.l.TARGET
    assert len(coord)==4060 and len(unique)==4060-4*4*9
    assert not set(map(tuple,target[:,:2])).intersection(map(tuple,unique[:,:2]))
    def at(x):
        i,j,k=x.T
        return z[:,k,i+64,j+64]
    h=at(unique)[:,inv]
    q=np.stack([at(address+np.array([0,0,t]))for t in D],1)
    y=np.stack([at(target+np.array([0,0,t]))for t in D],1).astype(np.float64)
    assert np.array_equal(h,at(coord)) and m.verify(torch.from_numpy(h),g)
    assert min(D)-2>unique[:,2].max()
    assert len(set(map(tuple,address)))==75
    assert not set(map(tuple,target[:,:2])).intersection(map(tuple,address[:,:2]))
    return h,q,y[:,:,16:]-y[:,:,:16]


def extract(root,home):
    inv={}
    checks=[]
    signatures={}
    starts={}
    ids={}
    seed={}
    for p in data.PANELS:
        meta=[]
        examples=[]
        refs={}
        for k,i,entry in data.jobs(home):
            if p!=k:continue
            path=data.file(home,k,i)
            assert ar.stamp(path)==entry["sha"] and path.stat().st_size==entry["size"]
            refs[i]=entry
            with h5py.File(path,"r") as r:
                a=r["trajectory"][:,:,:,:,0]
                assert a.shape==(200,15,128,128)
                assert a.dtype==np.float32 and np.isfinite(a).all()
                for j in range(len(a)):
                    d=json.loads(r["metadata"][j])
                    assert d["regime"]==data.REGIONS[i]
                    t=np.asarray(d["stored_time_values"])
                    assert t.shape==(15,)and np.all(np.diff(t)>0)
                    meta.append(dict(file=i,row=j,id=d["sample_id"],regime=d["regime"],
                         split=d["split"],seed=d["seed"],initial=c.digest(a[j,0]).hex(),
                         macro=d["macro_sample_index"],step=float(np.median(np.diff(t))),
                         spacing=float(np.max(abs(np.diff(t)/np.mean(np.diff(t))-1.)))))
                examples.append(a)
        z=np.concatenate(examples)
        starts[p]=set(v["initial"]for v in meta)
        ids[p]=set(v["id"]for v in meta)
        seed[p]=set(v["seed"]for v in meta)
        assert len(ids[p])==len(meta)==600
        print(p,"unique",len(starts[p]),len(seed[p]),Counter(v["split"]for v in meta),
              "spacing",max(v["spacing"]for v in meta),flush=True)
        tokens={}
        for g in GAPS:
            h,q,y=packet(z,g)
            assert h.shape==(600,4060)and q.shape==(600,2,75)and y.shape==(600,2,16)
            hist=save(root/"instrument"/f"{p}{g}.npz",h=h,q=q)
            ans=save(root/"answer"/f"{p}{g}.npz",z=y)
            tokens[str(g)]=dict(instrument=hist,answer=ans)
            signatures[p,g]=c.signature(h,q)
            a,b,d=signatures[p,g]
            checks.append(dict(panel=p,gap=g,n=len(z),initial=len(starts[p]),seeds=len(seed[p]),ids=len(ids[p]),
                         history=len(a),query=len(b),combined=len(d),count=len(m.layout(g)[1]),now=75,
                         spacing=max(v["spacing"]for v in meta),
                         splits=" ".join(str(k)+"="+str(v)for k,v in Counter(z0["split"]for z0 in meta).items())))
        path=root/"metadata"/(p+".json")
        ar.put(path,dict(meta=tokens,runs=meta,source=refs))
        inv[p]=dict(n=600,t=2,record=ar.stamp(path),instrument={str(g):tokens[str(g)]["instrument"]for g in GAPS})
    table(root/"census.csv",checks)
    rows=[dict(left=a,right=b,initial=len(starts[a]&starts[b]),seeds=len(seed[a]&seed[b]),ids=len(ids[a]&ids[b]))
          for a,b in itertools.combinations(data.PANELS,2)]
    for a,b in itertools.product(data.PANELS,repeat=2):
        m0=ar.get(home/first.INPUT/"metadata"/(a+".json"))["runs"]
        c0=len(starts[b]&{v["initial"]for v in m0})
        c1=len(seed[b]&{v["seed"]for v in m0})
        c2=len(ids[b]&{v["id"]for v in m0})
        rows.append(dict(left="prior_"+a,right=b,initial=c0,seeds=c1,ids=c2))
        assert c0==c2==0
    table(root/"shared.csv",rows)
    print("shared",rows)
    overlap=[]
    def compare(label,a,g,x,p):
        if g not in GAPS:return
        values=[len(u&v)for u,v in zip(x,signatures[p,g])]
        overlap.append(dict(source=label,old=a,new=p,gap=g,history=values[0],query=values[1],combined=values[2]))
    for a,b in itertools.combinations(data.PANELS,2):
        for g in GAPS:compare("175",a,g,signatures[a,g],b)
    for label,a,g,h,q in c.earlier(home):
        x=c.signature(h,q)
        for p in data.PANELS:compare(label,a,g,x,p)
    for a,g in c.plans():
        if g not in GAPS:continue
        x=c.signature(*(v.numpy()for v in c.b.observed(home,a,g,"cpu")))
        for p in data.PANELS:compare("140",a,g,x,p)
    for label,module in (("153",older),("165",newer),("170",first)):
        for a,g in module.plans():
            if g not in GAPS:continue
            x=c.signature(*(v.numpy()for v in module.get(home,a,g,"cpu")))
            for p in data.PANELS:compare(label,a,g,x,p)
    table(root/"overlap.csv",overlap)
    print("overlap",len(overlap),*[sum(v[j]for v in overlap)for j in ("history","query","combined")])
    assert all(not v["combined"]for v in overlap)
    ar.put(root/"inventory.json",inv)
    print("inventory",ar.stamp(root/"inventory.json"),flush=True)
    archive(home,root,["inventory.json","census.csv","shared.csv","overlap.csv"],"pack175_")


if __name__=="__main__":
    name,path=sys.argv[1:]
    root=Path(name)
    for k in ("metadata","instrument","answer"):(root/k).mkdir(exist_ok=True)
    extract(root,Path(path))
