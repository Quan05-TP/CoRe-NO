"""H406 exploratory paired readout. H393 scores were known before implementing H404."""
from pathlib import Path
import sys,math,numpy as np,torch
from . import engine404 as e,blind392 as b,warm391 as p,sound363 as w,test373 as v
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="judge406a"
LOCK="ade2188e665ae9b3a52b8044fc75046f9b66922b72aab1142dca3fcfe9c266c8"
LOCK2="12e5c9e718d3659f8907bf6c8f24ab8e777d2a4780674a51fb64eefbeecedbf6"
NAMES=(*b.METHODS,*e.METHODS,"oracle")
assert len(set(NAMES))==len(NAMES)
FIELDS=("image","deep","shallow","forward","replay","physical","center")
def one(root,home,i):
    t=w.warm()
    wave=w.Wave()
    path=home/b.ROOT/"sealed.json"
    assert ar.stamp(path)==LOCK
    info=ar.get(path)
    assert info["methods"]==list(b.METHODS)
    q=path.parent/f"prediction{i}.npz"
    assert ar.stamp(q)==info["predictions"][i]
    path2=home/e.ROOT/"sealed.json"
    assert ar.stamp(path2)==LOCK2
    info2=ar.get(path2)
    assert info2["methods"]==list(e.METHODS) and info2["warm"]==info["warm"]==e.l.LOCK
    q2=path2.parent/f"prediction{i}.npz"
    assert ar.stamp(q2)==info2["predictions"][i]
    def read(name):
        path=home/p.SOURCE/"sealed.json"
        assert ar.stamp(path)==p.LOCK
        f=path.parent/f"{name}{i}.npz"
        assert ar.stamp(f)==ar.get(path)["records"][i]["files"][name]
        with np.load(f,allow_pickle=False)as g:return {k:torch.from_numpy(g[k]).cuda()for k in g.files}
    observed=read("query")["y"]
    hidden=read("truth")
    x=hidden["x"];c=hidden["c"]
    R=v.resize(dtype=torch.float32)
    z=v.reduce(x,R)
    assert x.shape==(512,16384)and c.shape==(1,1,128,128)
    den=x.norm(dim=1)
    rows=[];units=[]
    def replay(src,coef):
        return torch.cat([wave.forward(a,w.coefficient(coef))[0]for a in src.split(128)])
    def medium(coef,area):
        return float((coef[area]-c[area]).norm()/c[area].norm())
    with np.load(q,allow_pickle=False)as pri,np.load(q2,allow_pickle=False)as inc:
        for name in NAMES:
            if name=="oracle":
                coef=c
                u=b.decode(v.operator(wave,c),observed)
            else:
                pred=inc if name in e.METHODS else pri
                u=torch.from_numpy(pred[name]).cuda()
                coef=torch.from_numpy(pred[name+"_speed"]).cuda()
            fwd=replay(z,coef)
            rep=replay(v.reduce(u,R),coef)
            err=x-u
            values=torch.stack([err.norm(dim=1)/den,err[:,8192:].norm(dim=1)/den,err[:,:8192].norm(dim=1)/den,
                 (fwd-observed).norm(dim=1)/observed.norm(dim=1),(rep-observed).norm(dim=1)/observed.norm(dim=1),
                 den.new_full(den.shape,medium(coef,np.s_[:,:,:,:])),den.new_full(den.shape,medium(coef,np.s_[:,:,:64,32:96]))],1)
            assert torch.isfinite(values).all()
            if name=="oracle":assert float(values[:,3].max())<3.e-5
            g=values.cpu().numpy()
            units.append(g)
            for j,dist in enumerate(("straight","curved")):
                rows.append(dict(m=i,method=name,source=dist,**dict(zip(FIELDS,g[j*256:j*256+256].astype(float).mean(0)))))
    stamp=save(root/f"err{i}.npz",err=np.stack(units))
    ar.put(root/f"r{i}.json",dict(rows=rows,sha=stamp))
    print("end",i,round(tick()-t,1),flush=True)
def summary(root,home):
    records=[];units=[]
    for i in range(8):
        r=ar.get(root/f"r{i}.json")
        f=root/f"err{i}.npz"
        assert ar.stamp(f)==r["sha"]
        records+=r["rows"]
        with np.load(f,allow_pickle=False)as g:units.append(g["err"])
    X=np.stack(units).astype(float)
    assert X.shape==(8,len(NAMES),512,len(FIELDS))
    table(root/"media.csv",records)
    rng=np.random.default_rng(18882)
    n=10000
    W=rng.multinomial(256,np.ones(256)/256,size=n)/256.
    M=rng.multinomial(8,np.ones(8)/8,size=n)/8.
    summary=[];pair=[]
    for j,src in enumerate(("straight","curved")):
        z=X[:,:,256*j:256*j+256]
        means=z.mean((0,2))
        for k,m in enumerate(NAMES):summary.append(dict(source=src,method=m,**dict(zip(FIELDS,means[k]))))
        u=NAMES.index("implicit")
        others=[k for k,m in enumerate(NAMES)if m not in ("implicit","oracle")]
        for q,key in enumerate(FIELDS):
            x=z[:,:,:,q]
            draws=np.einsum("jmq,iq,ij->im",x,W,M,optimize=True)
            for k in [*others,None]:
                a=means[u,q]
                sel=k if k is not None else others[means[others,q].argmin()]
                delta=(draws[:,k]if k is not None else draws[:,others].min(1))-draws[:,u]
                lo,hi=np.quantile(delta,[.025,.975])
                b0=means[sel,q]
                wins=int(((x[:,sel]-x[:,u]).mean(1)>0).sum())
                r=dict(source=src,field=key,control=NAMES[k]if k is not None else "best",fixed=NAMES[sel],
                       primary=a,ref=b0,delta=b0-a,percent=(1.-a/b0)*100.,lo=lo,hi=hi,media=wins,
                       queries=int(((x[:,sel]-x[:,u]).mean(0)>0).sum()))
                pair.append(r)
                if k is None and key in ("image","deep","forward","physical"):
                    print(src,key,r["fixed"],*[round(float(v),6)for v in (a,b0,lo,hi)],wins)
        print(src,[(k,round(means[l,0],5))for l,k in enumerate(NAMES)])
    table(root/"means.csv",summary)
    table(root/"paired.csv",pair)
    files=["media.csv","means.csv","paired.csv"]
    ar.put(root/"sealed.json",dict(source=LOCK,addition=LOCK2,hashes={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack406_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:one(root,home,int(job))
