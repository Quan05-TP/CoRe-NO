"""A disjoint complement of examples with identical current measurements."""
from pathlib import Path
import sys,time,torch,numpy as np
from . import paired90 as sim,train83 as old,inputs83 as x
from .registry import ar,table,save

ROOT="source91a"
ROWS=16
PER=64
N={"field":16,"choice":4}
SIZE={k:2*v*PER*ROWS for k,v in N.items()}
SEED=910425041


def key(i,role,k,j):return SEED+100000*(role=="choice")+10000*i+k*PER+j


def prepare(root,i,role,k):
    values=[]
    g=(14,4)[k%2]
    for j in range(PER):
        seed=key(i,role,k,j)
        mode=sim.MODES[j%4]
        scen=sim.FAMILIES[(j//4)%2]
        width=(4.8,8.,12.,16.)[(j//8)%4]
        h,q,y,r=sim.case(seed,g,mode,width,scen,ROWS)
        values.append((h,q,y,r))
    h,q,y=[np.concatenate(v,axis=0)for v in zip(*(z[:3]for z in values))]
    rows=[v[-1]for v in values]
    assert h.shape==(PER*ROWS,2,4060)and q.shape==(PER*ROWS,75)and y.shape==(PER*ROWS,2,16)
    name=root/str(i)/role/f"{k}.npz"
    name.parent.mkdir(parents=True,exist_ok=True)
    sha=save(name,h=h,q=q,y=y)
    info=dict(slot=i,role=role,gap=g,group=k,count=len(h),sha=sha,
            first=rows[0]["seed"],last=rows[-1]["seed"],discrepancy=max(v["mismatch"]for v in rows))
    ar.put(name.with_suffix(".json"),info)
    return info


def build(root,i):
    start=time.time()
    torch.set_num_threads(1)
    out=[]
    for role,n in N.items():
        for k in range(n):
            v=prepare(root,i,role,k)
            out.append(v)
            print(i,role,k,v["gap"],v["discrepancy"],round(time.time()-start,1),flush=True)
    table(root/f"diagnose{i}.csv",out)
    print("end",i,flush=True)


def verify(home,i,role,k):
    f=home/ROOT/str(i)/role/f"{k}.npz"
    v=ar.get(f.with_suffix(".json"))
    assert v["slot"]==i and v["role"]==role and v["group"]==k
    assert v["first"]==key(i,role,k,0)and v["last"]==key(i,role,k,PER-1)
    assert v["gap"]==(14,4)[k%2]and v["count"]==PER*ROWS and v["discrepancy"]<5.e-9
    return f,v


def load(home,i,role,k,device):
    f,v=verify(home,i,role,k)
    z=ar.load(f,v["sha"])
    h,q,y=[torch.as_tensor(z[s],device=device)for s in ("h","q","y")]
    return v["gap"],h,q,y


def paired(h,q,g,y,block=64):
    pieces=[]
    for a,b,t in zip(h.split(block),q.split(block),y.split(block)):
        # Common scale for both losses. The two inputs are forwarded
        # separately by the same model. No pair ID is part of the features.
        f,s=x.compose(a.flatten(0,1),b.repeat_interleave(2,0)[:,None],g)
        s=s.reshape(-1,2)
        assert torch.equal(s[:,0],s[:,1])
        z=torch.maximum(s[:,:1],x.rms(t).amax(-1,True)/12.)
        p=torch.cat((f[:,0].unflatten(0,(-1,2)),(x.ctr(t)/z[...,None]).float(),
             (s/z).float()[...,None],torch.full_like(s[...,None],float(g),dtype=torch.float)),2)
        pieces.append(p)
    return torch.cat(pieces)


if __name__=="__main__":
    job,path,i,total=sys.argv[1:]
    assert int(total)==8 and job==ROOT
    build(Path(job),int(i))
