"""H188. Native observation geometry. No spatial interpolation or hidden labels in inputs."""
import itertools,json,sys,h5py
import numpy as np
from pathlib import Path
from functools import lru_cache
from collections import Counter
from . import fetch187 as r,short170 as short,common146 as c,bases176 as old,bases171 as prior
from .registry import ar,table,save
from .report69 import archive
G=14
TICKS=(13,14)
GROUPS=(*r.SPECTRA,"native")
NATIVE={"Flux":(100,64),"Vortex":(800,64),"Driven":(201,160)}
ROOT="release188a"


def corner():
    base=np.unique(np.vstack([short.l.array(G).reshape(-1,3),short.l.TARGET])[:,:2],axis=0)
    assert len(base)==97
    def choices(i,j):
        tmp=[]
        for x,y in itertools.product(range(28,33),repeat=2):
            shift=(i*x,j*y)
            z=(base+shift+32)%64-32
            if np.max(abs(z+.5),axis=1).min()>=15.5:
                tmp.append(((x-28)**2+(y-28)**2,shift,set(map(tuple,z))))
        return sorted(tmp)
    blocks=[choices(i,j)for i,j in itertools.product((-1,1),repeat=2)]
    for combo in itertools.product(*blocks):
        if len(set.union(*(b[2]for b in combo)))==388:return tuple(t[1]for t in combo)
    raise AssertionError("no 388-station solution")


@lru_cache(None)
def layout(n):
    a=short.layout(G)[0].copy()
    shifts=short.l.SHIFTS
    if n==64:
        shifts=corner()
        base=a.copy()
        for u,v in zip(short.l.SHIFTS,shifts):
            ix=(np.sign(base[:,:2])==np.sign(u)).all(1)
            a[ix,:2]=(a[ix,:2]+np.array(v)-u+32)%64-32
    else:assert n in (128,160)
    unique,idx,inv=np.unique(a,axis=0,return_index=True,return_inverse=True)
    assert np.array_equal(unique[inv],a)
    assert len(a)==4060 and len(unique)==3916 and len(np.unique(a[:,:2],axis=0))==388
    assert [int((unique[:,2]==t).sum())for t in range(11)]==[36]+[388]*10
    address=short.l.array(G)[0]
    assert len(set(map(tuple,address)))==75
    assert min(TICKS)+address[:,2].min()>unique[:,2].max()
    xy=np.vstack([address[:,:2],a[:,:2]])
    assert abs(xy+.5).max()<n/2.
    assert abs(xy+.5).max(axis=1).min()>=15.5
    assert not set(map(tuple,xy))&set(short.l.CORE)
    return a,unique,idx,inv,shifts


def packet(z,n):
    a,unique,idx,inv,_=layout(n)
    def read(addr):
        x,y,t=addr.T
        return z[:,t,x+n//2,y+n//2]
    h=read(unique)[:,inv]
    q=np.stack([read(short.l.array(G)[0]+(0,0,t))for t in TICKS],1)
    target=np.stack([read(short.l.TARGET+(0,0,t)) for t in TICKS],1).astype(np.float64)
    assert np.array_equal(h,read(a))
    if n==128:
        from .prepare175 import packet as verify
        for u,v in zip(verify(z,G),(h,q,target[:,:,16:]-target[:,:,:16])):assert np.array_equal(u,v)
    return h,q,target[:,:,16:]-target[:,:,:16]


def extract(home,keys,g,p):
    n=NATIVE[p][1]if p in NATIVE else 128
    refs=[]
    meta=[]
    vals=[]
    if p in NATIVE:
        path=r.file(home,p,0)
        entry=keys[p,0]
        assert path.stat().st_size==entry["size"] and ar.stamp(path)==entry["sha"]
        refs.append(entry)
        with h5py.File(path,"r")as f:
            a=f["valid/u"]
            t=np.asarray(f["valid/t"],np.float64)
            length=NATIVE[p][0]
            stride=max(1,(length-1)//100)
            assert a.shape==(256,length,n,n)and t.shape==(length,) and (np.diff(t)>0.).all()
            spacing=np.diff(t[:15*stride:stride])
            rel=float(np.max(abs(spacing/spacing.mean()-1.)))
            assert rel<.0005
            for i in range(0,256,16):
                z=a[i:i+16,:15*stride:stride]
                assert z.shape==(16,15,n,n)
                vals.append(z)
                for j,v in enumerate(z):
                    meta.append(dict(file=0,row=i+j,id=p+"_"+str(i+j),initial=c.digest(v[0]).hex(),
                                     split="validation",regime="all",stride=stride,spacing=rel))
    else:
        for j,r0 in enumerate(r.REGIONS):
            i=j+g*3
            path=r.file(home,p,i)
            entry=keys[p,i]
            assert path.stat().st_size==entry["size"] and ar.stamp(path)==entry["sha"]
            refs.append(entry)
            with h5py.File(path,"r")as f:
                z=f["trajectory"][:,:,:,:,0]
                assert z.shape==((67,67,66)[j],15,n,n)
                vals.append(z)
                for a,v in enumerate(z):
                    d=json.loads(f["metadata"][a])
                    t=np.asarray(d["stored_time_values"])
                    assert d["regime"]==r0 and t.shape==(15,) and np.all(np.diff(t)>0)
                    meta.append(dict(file=j,row=a,id=d["sample_id"],initial=c.digest(v[0]).hex(),
                          split=d["split"],regime=r0,stride=1,seed=d["seed"],
                          spacing=float(np.max(abs(np.diff(t)/np.mean(np.diff(t))-1.)))))
    z=np.concatenate(vals)
    assert z.dtype==np.float32 and np.isfinite(z).all()
    assert len(z)==len(meta)==len({v["id"]for v in meta})
    assert len(z)==(256 if p in NATIVE else 200)
    return n,refs,meta,packet(z,n)


def run(root,home,which):
    keys={(p,i):v for p,i,v in r.jobs(home)}
    rows=[]
    signatures={}
    inv={}
    initials={}
    for g in which:
        for p in (NATIVE if g==3 else r.PANELS):
            label=str(g)+"_"+p
            n,refs,meta,(h,q,y)=extract(home,keys,g,p)
            assert h.shape==(len(meta),4060)and q.shape==(len(meta),2,75)and y.shape==(len(meta),2,16)
            sig=c.signature(h,q)
            signatures[label]=sig
            initials[label]={v["initial"]for v in meta}
            item=root/"metadata"/(label+".json")
            history=save(root/"instrument"/(label+".npz"),h=h,q=q)
            answer=save(root/"answer"/(label+".npz"),z=y)
            ar.put(item,dict(answer=answer,source=refs,runs=meta,layout=layout(n)[-1]))
            inv[label]=dict(history=history,record=ar.stamp(item),n=len(meta),grid=n)
            line=dict(panel=label,n=len(meta),grid=n,stride=meta[0]["stride"],h=len(sig[0]),q=len(sig[1]),
                      both=len(sig[2]),initial=len(initials[label]),spacing=max(v["spacing"]for v in meta),
                      split=" ".join(str(x)+"="+str(y) for x,y in Counter(v["split"]for v in meta).items()),
                      shifts=str(layout(n)[-1]))
            print(line,flush=True)
            rows.append(line)
    table(root/"census.csv",rows)
    overlap=[]
    def compare(a,b,x,t):
        counts=[len(u&v)for u,v in zip(x,signatures[b])]
        overlap.append(dict(left=a,right=b,initial=len(t&initials[b]),history=counts[0],query=counts[1],both=counts[2]))
    for a,b in itertools.combinations(inv,2):compare(a,b,signatures[a],initials[a])
    for source,d in (("170",prior),("175",old)):
        for p in d.PARTS:
            h,q=d.get(home,p,G,"cpu")
            t={v["initial"]for v in ar.get(home/d.INPUT/"metadata"/(p+".json"))["runs"]}
            x=c.signature(h.numpy(),q.numpy())
            for b in inv:compare(source+"_"+p,b,x,t)
    if which==(3,):
        prev=home/ROOT
        for a,item in ar.get(prev/"inventory.json").items():
            d=ar.load(prev/"instrument"/(a+".npz"),item["history"])
            t={v["initial"]for v in ar.get(prev/"metadata"/(a+".json"))["runs"]}
            x=c.signature(d["h"],d["q"])
            for b in inv:compare(a,b,x,t)
    table(root/"overlap.csv",overlap)
    print("overlaps",len(overlap),*[sum(v[k]for v in overlap)for k in ("initial","history","query","both")])
    assert not any(v["both"]for v in overlap)
    ar.put(root/"inventory.json",inv)
    print("inventory",ar.stamp(root/"inventory.json"))
    archive(home,root,["inventory.json","census.csv","overlap.csv"],"pack188n_"if which==(3,)else"pack188_")


if __name__=="__main__":
    folder,path,which=sys.argv[1:]
    assert which in ("periodic","native","check")
    if which=="check":
        for n in (64,128,160):print(n,layout(n)[-1],flush=True)
    else:
        root=Path(folder)
        for name in ("metadata","instrument","answer"):(root/name).mkdir(exist_ok=True)
        run(root,Path(path),(0,1,2)if which=="periodic"else(3,))
