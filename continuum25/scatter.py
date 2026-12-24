"""Curate The Well scattering pressure, separate from the primary reserve."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import sys,json,time,io
import numpy as np
from observatory.h15.ranges import sha,read,write,request,put,npfile
from . import intake as I

SOURCES=(("Discontinuous","discontinuous",10),("Inclusions","inclusions",26))
NAMES=tuple(a for a,b,c in SOURCES)
COUNT=200
SEED=23247173


def order():
    return np.random.default_rng(SEED).permutation(COUNT)


def prior():
    from observatory.h19 import pressure as P
    A=P.acoustic
    used=P.sound.history.exclusions()|set(P.sound.history.plan()["groups"]["test"])
    used.update(r["group"]for e in (True,False)for r in A.selection(e))
    used.update(r["group"]for r in P.sound.selection())
    used.update(r["name"]for s in (P.materials,P.previous,P)for r in s.files())
    return used


def projection():
    ids=np.floor((np.arange(256)+.5)*20/256).astype(int)
    b=np.eye(20,dtype=float)[ids].T
    assert (b.sum(0)==1).all()and b.sum(1).min()>=12
    return b/b.sum(1,keepdims=True)


def one(root,item):
    from observatory.h15 import acoustic as A
    k,url,j,base,header=item
    folder=root/"sealed"/k
    path=folder/"proof"/f"{j}.json"
    ident=base+f"-{j:03d}"
    fp=folder/"cache"/f"{j}.npz"
    fy=folder/"reference"/f"{j}.npz"
    if path.exists():
        row=json.loads(path.read_bytes())
        assert (row["name"]==ident and row["header"]==header and row["url"]==url
            and row["input"]==sha(fp.read_bytes()) and row["response"]==sha(fy.read_bytes()))
        return
    offset=A.FIELDS[0][1]+102*j*A.BLOCK
    def pull(t,n):
        p=offset+t*A.BLOCK
        try:
            return request(url,p,n*A.BLOCK,A.TOTAL,tries=4)[0]
        except OSError:
            if n<=1:
                raise
            m=n//2
            return pull(t,m)+pull(t+m,n-m)
    init=sha(pull(0,1))
    y=pull(38,15)
    buf=np.frombuffer(y,dtype="<f4").reshape(15,256,256)
    assert np.isfinite(buf).all()
    b=projection()
    h=(b@buf@b.T).astype("<f4")
    delta=np.diff(h[None,-7:,5:15,5:15],axis=1)
    hist=h[:13].copy()
    hist[:,5:15,5:15]=0.
    assert not np.any(hist[:,5:15,5:15])
    npfile(fp,x=hist)
    npfile(fy,delta=delta)
    write(path,dict(name=ident,header=header,url=url,initial=init,raw=sha(y),
                   input=sha(fp.read_bytes()),response=sha(fy.read_bytes())))


def collect(root,workers=5):
    from observatory.h15 import acoustic as A
    old=prior()
    q=[]
    for panel,k,i in SOURCES:
        g=f"Acoustic-train-acoustic_scattering_{k}_chunk_{i}"
        assert not any(s.startswith(g+"-")for s in old)
        u=A.url(k,i,"train")
        h=A.check_header(root/"scatter",u)
        q.extend((panel,u,j,g,h)for j in range(100))
    print("excluded",len(old),"selected",len(q),flush=True)
    errors=[]
    start=time.monotonic()
    with ThreadPoolExecutor(workers)as p:
        fs={p.submit(one,root,v):v[0:3:2]for v in q}
        for i,f in enumerate(as_completed(fs)):
            try:
                f.result()
            except Exception as e:
                print("failure",fs[f],e,flush=True)
                errors.append(fs[f])
            if i%10==9:
                print("handled",i+1,len(errors),round(time.monotonic()-start,1),flush=True)
    if errors:
        raise RuntimeError(errors)
    assemble(root)


def assemble(root):
    g=I.sites()
    i,j,t=g.T
    tags=[]
    rows=[]
    keys=[]
    for fam in NAMES:
        fold=root/"sealed"/fam
        for a in range(100):
            proof=fold/"proof"/f"{a}.json"
            c=json.loads(proof.read_bytes())
            tags.append([fam,a,sha(proof.read_bytes()),c["input"],c["response"]])
            keys.append(c["initial"])
            p=fold/"cache"/f"{a}.npz"
            assert sha(p.read_bytes())==c["input"]
            x=read(p)["x"]
            assert x.shape==(13,20,20)and not x[:,5:15,5:15].any()
            rows.append(x[12+t,i,j])
    seq=np.stack(rows)[order()]
    assert seq.shape==(COUNT,813)and len(np.unique(seq,axis=0))==COUNT
    arrays={}
    for k,idx in I.arrays().items():
        z=np.ascontiguousarray(seq[:,idx])
        u=io.BytesIO()
        np.save(u,z,allow_pickle=False)
        put(root/"scatter"/(k+".npy"),u.getvalue())
        arrays[k]=dict(positions=I.tag(idx),array=I.tag(z),file=sha(u.getvalue()))
    f=root/"scatter"/"scatter.json"
    write(f,dict(items=tags,origins=keys,count=COUNT,seed=SEED,arrays=arrays))
    print("done",len(set(keys)),[len(set(keys[b:b+100]))for b in (0,100)],sha(f.read_bytes()))


if __name__=="__main__":
    collect(Path(sys.argv[1]),int(sys.argv[2]))
