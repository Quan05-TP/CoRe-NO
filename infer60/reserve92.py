"""Write one copy of each shared packet, away from the future answer file.

The final-state hash covers the random seeds as well as the measurements.
No response scores, differences, or other label statistics are exported.
"""
from pathlib import Path
import time,sys
import numpy as np
from . import paired90 as source
from .registry import save,ar

COUNT=128
ROOT="reserve92a"
GAPS=source.GAPS
MODES=source.MODES
CASES=source.FAMILIES


def plans():
    for g in GAPS:
        for mode in MODES:
            for test in CASES:
                yield f"{mode}_{test}_{g}",g,mode,test


def archive(root,i,num):
    start=time.time()
    for j,(name,g,m,s)in enumerate(plans()):
        if j%num!=i:continue
        h,q,y,meta=source.build("final",g,m,s,COUNT)
        assert h.shape==(COUNT,2,4060) and q.shape==(COUNT,75)
        assert y.shape==(COUNT,2,16)
        assert np.isfinite(y).all()
        assert h.dtype==q.dtype==np.float32 and y.dtype==np.float64
        discrepancy=max(float(t['mismatch']) for t in meta)
        assert discrepancy<5.e-9
        assert [row['seed']for row in meta]==[source.units("final",g,m,k)for k in range(COUNT)]
        assert np.all((h[:,0]==h[:,1]).all(-1)==(s=="Unseen"))
        # Independently transform ordering. Does not change pair membership.
        rng=np.random.default_rng(92226477+j)
        idx=rng.permutation(COUNT*2)
        z=h.reshape(-1,h.shape[-1])[idx].copy()
        a=save(root/"instrument"/(name+".npz"),h=z,q=q[idx//2,None,:])
        b=save(root/"answer"/(name+".npz"),z=y,restore=np.argsort(idx))
        ar.put(root/"metadata"/(name+".json"),dict(arm=s,mode=m,gap=g,n=COUNT,
               seed=meta[0]["seed"],maxdiff=discrepancy,instrument=a,answer=b))
        print(name,COUNT,discrepancy,round(time.time()-start,1),flush=True)
    print("end",i,flush=True)


def check(root):
    book={}
    seen=set()
    for name,g,m,s in plans():
        info=root/"metadata"/(name+".json")
        rec=ar.get(info)
        assert rec['seed']==source.units("final",g,m,0)
        assert rec['n']==COUNT and rec['gap']==g and rec['arm']==s and rec['mode']==m
        assert rec['maxdiff']<5.e-9
        for part in ("instrument","answer"):
            sha=ar.stamp(root/part/(name+".npz"))
            assert sha==rec[part] and sha not in seen
            seen.add(sha)
        book[name]=dict(record=ar.stamp(info),instrument=rec['instrument'],n=2*COUNT,t=1)
    ar.put(root/"inventory.json",book)
    print("reserve",len(book),sum(v["n"]for v in book.values())//2,
          ar.stamp(root/"inventory.json"),flush=True)


if __name__=="__main__":
    job,home,*args=sys.argv[1:]
    root=Path(home)/job
    assert job==ROOT
    if args==["check"]:check(root)
    else:
        for n in ("instrument","answer","metadata"):
            (root/n).mkdir(parents=True,exist_ok=True)
        archive(root,*map(int,args))
