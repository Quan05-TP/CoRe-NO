"""Partition long simulators without changing the sample stream.

A new start draws all of its randomness in reset() and in the
coordinates. Time integration consumes no random numbers. To skip
a trajectory call those two samplers, then skip its deterministic
steps. Each shard preserves the global age and sample index.
"""
import numpy as np
import torch
from relay35 import cells
from reach33 import widths
from aperture32 import sources,sound
from relay34 import material

PLAN=dict(width=(8,3,"WidthStudy"),cross=(8,4,"CrossStudy"),flow=(4,6,"flowStudy"),
          fieldLayer=(4,256,"LayerStudy"),fieldGauss=(4,256,"GaussStudy"),
          wideLayer=(4,128,"LayerStudy"),wideGauss=(4,128,"GaussStudy"))


def shard(k,i,dest):
    from . import prepare as P
    n,count,base=PLAN[k]
    start=i*count
    assert 0<=i<n and dest.name==base+".npz"
    dest.parent.mkdir(parents=True,exist_ok=True)
    if k=="width":
        return widths.make(dest,3317127,count,skip=start)
    if k=="flow":
        return sources.convection(dest,3217513,count,skip=start)
    if k=="cross":
        return cells.integrate(dest.parent,"Study",batches=count,skip=start)
    b=int(k.endswith("Gauss"))
    if k.startswith("wide"):
        # 128 is a multiple of the mesh schedule period.
        return sound.simulate(dest,3310001+2000*b+start,b==0,count,sides=(80,100,120,140))
    return P.pressure_bank(dest.parent,b,limit=count,skip=start)


def combine(k,files,dest):
    # Allocate exactly one result array on the host per joined job.
    n,count,base=PLAN[k]
    assert len(files)==n and dest.name==base+".npz"
    attrs={}
    for j,p in enumerate(files):
        with np.load(p,allow_pickle=False)as a:
            assert "values"in a.files
            if j==0:
                m=a["values"]
                size=len(m)
                shape=(size*n,)+m.shape[1:]
                out=np.empty(shape,dtype=np.float32)
            else:m=a["values"]
            assert m.shape==(size,)+shape[1:]and np.isfinite(m).all()
            out[j*size:(j+1)*size]=m
            for key in a.files:
                if key=="values":continue
                v=a[key]
                if j==0:attrs[key]=v
                elif key=="ages"or (key=="side"and k.startswith("wide")):
                    attrs[key]=np.concatenate([attrs[key],v])
                elif key in ("error","maxerr"):attrs[key]=np.maximum(attrs[key],v)
                elif key=="seed"and k.startswith("wide"):
                    assert v==attrs[key]+j*count
                else:assert np.array_equal(attrs[key],v),(key,k)
    if k.startswith("field"):attrs["batches"]=count*n
    if k.startswith("field")or k=="cross":material.save(dest,out,**attrs)
    else:sources.store(dest,out,**attrs)


def schedule(root,tasks):
    def pieces(k):
        count,_,base=PLAN[k]
        return [root/"shards"/(k+str(i))/(base+".npz")for i in range(count)]
    jobs={}
    # Interleave trajectories of different cost. Avoid a final long
    # serial simulation in the common worker queue.
    for i in range(max(n for n,_,_ in PLAN.values())):
        for k,(n,_,_)in PLAN.items():
            if i>=n:continue
            p=pieces(k)[i]
            jobs[k+"Part"+str(i)]=[p],lambda k=k,i=i,p=p:shard(k,i,p)
    jobs.update({k:v for k,v in tasks.items()if k not in PLAN})
    for k in PLAN:
        dest=tasks[k][0][0]
        jobs[k]=[dest],lambda k=k,dest=dest:combine(k,pieces(k),dest)
    return jobs


def depends(root,k):
    if k not in PLAN:return False
    return any(not (root/(k+"Part"+str(i)+".json")).is_file()for i in range(PLAN[k][0]))
