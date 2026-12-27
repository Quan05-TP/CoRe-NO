"""Download only the measured frames and initial-state hashes. No fitting."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,time
import numpy as np
from observatory.h15 import acoustic as A
from observatory.h18 import smoke as S
from observatory.h15.ranges import request,read,sha,write,npfile
from continuum25.scatter import prior
from pathway.external import _Header
from interior50.extra import SITES,separate
from design43 import records as R

WAVES=(("Inclusion","inclusions",27,99,8036286464,"988abfbebc9cfc8fd902fe1706ebef0fd65c2a7888361f0031811e18e330bb82"),
       ("Interface","discontinuous",11,100,8111783936,"00a56e2af7456818ad2c3e3d6e5843f1340f9d9841a78c2873a07bd18fc68c5a"))


def extract(a,side):
    n=a.shape[0]
    assert a.shape==(n,7,side,side) and np.isfinite(a).all()
    rows=[]
    kinds=[]
    x,y=SITES.T-10
    for t in range(3):
        for h in ((1,3,6)if side==256 else (1,2,3)):
            for p in (side//4,side*3//4):
                for q in (side//4,side*3//4):
                    rows.append(a[:,t:t+5,p+h*x,q+h*y])
                    kinds.append([h,t])
    return np.stack(rows,1).astype("f"),np.array(kinds,dtype="i")


def header(fam,k,i,n,size,digest):
    import h5py
    u=A.url(k,i,"train")
    b=request(u,0,65536,size)[0].ljust(8388608,b"\0")+request(u,8388608,16384,size)[0]
    assert sha(b)==digest
    with h5py.File(_Header(b,size),"r")as f:
        v=f["t0_fields/pressure"]
        assert v.shape==(n,102,256,256)and v.dtype.str=="<f4"and not v.chunks
        assert v.id.get_offset()==50331648 and np.allclose(f["dimensions/time"][:],np.arange(102)*2./101)
    return u


def one(root,name,idx,j,u,base,block,total,first,side):
    folder=root/name
    dest=folder/f"{idx}-{j}.npz"
    proof=dest.with_suffix(".json")
    if proof.exists() and dest.exists():
        r=R.read(proof)
        assert r["url"]==u and r["base"]==base and r["digest"]==R.checksum(dest)
        return r
    raw=request(u,base,block,total)[0]
    data=request(u,base+first*block,7*block,total)[0]
    if proof.exists():
        prior_record=R.read(proof)
        assert prior_record["url"]==u and prior_record["base"]==base
        assert prior_record["initial"]==sha(raw) and prior_record["frames"]==sha(data)
    buf=np.frombuffer(data,"<f4"if side==256 else "<f8").reshape(1,7,side,side)
    w,g=extract(buf,side)
    assert w.shape==(1,36,5,len(SITES))
    npfile(dest,x=w[0],index=g)
    r=dict(url=u,base=base,initial=sha(raw),frames=sha(data),digest=R.checksum(dest))
    write(proof,r)
    return r


def collect(root,work,workers=5):
    old=prior()
    jobs=[]
    for name,k,i,n,size,digest in WAVES:
        assert not any(q.startswith(f"Acoustic-train-acoustic_scattering_{k}_chunk_{i}-")for q in old)
        u=header(name,k,i,n,size,digest)
        for j in range(n):
            jobs.append((name,j,j,u,50331648+j*102*A.BLOCK,A.BLOCK,size,46,256))
    def audit(item):
        S.audit(root,item)
        return S.url(item)
    with ThreadPoolExecutor(workers)as p:
        urls=list(p.map(audit,S.ITEMS))
    for idx,u in enumerate(urls):
        for j in range(24,32):
            jobs.append(("Buoyant",idx,j,u,5384+j*56*S.FRAME,S.FRAME,S.TOTAL,27,128))
    start=time.monotonic()
    failed=[]
    with ThreadPoolExecutor(workers)as p:
        fs={p.submit(one,root,*args):args[:3]for args in jobs}
        for i,f in enumerate(as_completed(fs)):
            try:f.result()
            except Exception as e:
                failed.append(fs[f])
                if len(failed)<5:print("issue",fs[f],type(e).__name__,str(e)[:112],flush=True)
            if i%20==0:print("reserved",i+1,len(jobs),len(failed),round(time.monotonic()-start),flush=True)
    if failed:raise IOError(str(failed[:10]))
    known={R.read(f)["initial"]for f in (work/"h18/smoke/proof").glob("*.json")}
    assert len(known)==152
    for f in (work/"h32/records/index").glob("Smoke*.json"):
        known.update(R.read(f)["facts"]["first"])
    assert len(known)==352
    for name in ("Inclusion","Interface","Buoyant"):
        rows=[]
        frames=[]
        facts=[]
        for key,idx,j,*_ in jobs:
            if key!=name:continue
            f=root/key/f"{idx}-{j}.npz"
            values=read(f)
            r=R.read(f.with_suffix(".json"))
            facts.append(dict(idx=idx,j=j,**r))
            frames.append(values["x"])
            rows.extend([0,idx,int(h),int(t)]for h,t in values["index"])
        starts={q["initial"]for q in facts}
        assert len(starts)==len(facts)
        if name=="Buoyant":assert starts.isdisjoint(known)
        separate(root,name,frames,rows,dict(records=facts))


if __name__=="__main__":
    collect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
