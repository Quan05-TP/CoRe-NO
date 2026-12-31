"""Augment the paired source with distinct nonstationary numerical trajectories.

Write compressed metadata, plus only the addresses used by each estimator.
No source augmentations reuse a held-out file, state, or training seed.
"""
from pathlib import Path
from functools import lru_cache
import math,sys,random,time,torch,numpy as np
from reach53.budget import configure,clock
from reach53.simulation import Solver
from . import multistep81 as sim,layout74 as l,network80 as n,train80 as tr
from .registry import ar,save,table
ASSIGN=("Wave","Wave","Tracer","Active","Wave","Tracer","Active","Wave")
SIZE=128
NUM=16
NT=37
BLOCKS={"field":48,"choice":8}
SRC="sequence81a"
GEN=810765120


def medium(seed,m):
    rng=random.Random(seed)
    if m=="Wave":return "wave",(rng.choice((1,2,3,5,7,11,14)),rng.randint(12,95),rng.randrange(3))
    if m=="Tracer":return "tracer",(rng.choice((1,2,3,4,6,8)),rng.randint(9,49),rng.randrange(3))
    assert m=="Active"
    return "active",(rng.choice((1,3,4,6,9,12)),rng.randint(12,60))


@lru_cache(None)
def table0(g):
    a=l.past(g)[0]
    b=l.array(g)[0]
    c=l.TARGET
    x=np.vstack((a,b,c))
    assert len(x)==4167
    assert (np.max(abs(x[:-32,:2]+.5),1)>=g+1.5).all()
    assert a[:,2].max()<26 and b[:,2].min()>=-2 and b[:,2].max()==0
    return torch.as_tensor(x,device="cuda",dtype=torch.int64)


def inspect(z,g,seed,views=NUM):
    # Uniform translations on the same torus, without changing spacing
    # or aliasing a historical address into a current target.
    gen=torch.Generator(device=z.device).manual_seed(seed)
    n=len(z)
    assert z.shape==(n,NT,128,128)
    xy=torch.randint(128*128,(n,views,1),generator=gen,device=z.device)
    clock0=torch.randint(28,NT,(n,views,1),generator=gen,device=z.device)
    a,b,t=table0(g).T
    idx=torch.arange(n,device=z.device)[:,None,None]
    timeidx=torch.cat((t[:4060].expand(n,views,4060),clock0+t[4060:]),-1)
    values=z[idx,timeidx,(xy//128+a)%128,(xy%128+b)%128]
    y=values[..., -16:].double()-values[...,-32:-16].double()
    x=values[...,:-32]
    # Correlated trajectory, independent measurement noise. The clean
    # target is the same for both gaps because queries use the same shift.
    dev=x[...,:4060].std(-1,keepdim=True)
    rand=lambda:torch.rand((n,views,1),generator=gen,device=z.device)
    gain=torch.where(rand()>.64,(rand()*9.-13.).exp(),0.)*dev
    out=x+gain*torch.randn(x.shape,device=z.device,generator=gen)
    return (out[...,:4060].flatten(0,1),out[...,4060:].flatten(0,1),y.flatten(0,1))


def seeds(i,role,b):
    assert 0<=i<8 and role in BLOCKS and 0<=b<BLOCKS[role]
    return GEN+100000*int(role=="choice")+1000*i+5*b


def path(root,i,role,b):
    return root/str(i)/role/(str(b)+".npz")


def verify(root,i,role,b):
    f=path(root,i,role,b)
    meta=ar.get(f.with_suffix(".json"))
    assert meta["seed"]==seeds(i,role,b)and meta["sha"]==ar.stamp(f)
    assert meta["samples"]==SIZE*NUM and meta["families"]==ASSIGN[(b+i)%len(ASSIGN)]
    return meta


def data(root,i,role,b):
    info=verify(root,i,role,b)
    z=ar.load(path(root,i,role,b))
    u,v,y=[torch.as_tensor(z[k],device="cuda")for k in ("h","q","y")]
    assert u.shape==(2,SIZE*NUM,4060)and v.shape==(2,SIZE*NUM,75)and y.shape==(SIZE*NUM,16)
    return [(g,u[j],v[j],y)for j,g in enumerate(l.GAPS)]


@torch.no_grad()
def build(root,i,role,b):
    f=path(root,i,role,b)
    if f.with_suffix(".json").exists():return verify(root,i,role,b)
    seed=seeds(i,role,b)
    m=ASSIGN[(b+i)%len(ASSIGN)]
    k,params=medium(seed,m)
    sim0=sim.Sequence(seed,SIZE,NT)
    start=clock("cuda")
    z=getattr(sim0,k)(*params)
    assert z.isfinite().all()and z.abs().amax()<=100.
    # Same initial discrete solver, same first 11 samples. Prefix tests
    # catch changes to the time or update conventions.
    if b<8:
        source=Solver(seed,SIZE,128,"cuda")
        ref=getattr(source,k)(*params)
        torch.testing.assert_close(z[:,:11],ref,rtol=1.e-5,atol=2.e-6)
    a,c,y=zip(*[inspect(z,g,seed+1)for g in l.GAPS])
    assert torch.equal(y[0],y[1])
    wall=clock("cuda")-start
    h,q=torch.stack(a),torch.stack(c)
    sha=save(f,h=h.cpu().numpy(),q=q.cpu().numpy(),y=y[0].cpu().numpy())
    meta=dict(seed=seed,sha=sha,node=i,role=role,number=b,families=m,frames=NT,
         trajectories=SIZE,samples=SIZE*NUM,step=params[0],burn=params[1],options=list(params[2:]),
         cfl=float(getattr(sim0,"cfl",0.)),seconds=wall,elapsed=clock("cuda")-start)
    ar.put(f.with_suffix(".json"),meta)
    return meta


def run(root,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    start=time.time()
    rows=[]
    for role,count in BLOCKS.items():
        for b in range(count):
            rec=build(root,i,role,b)
            rows.append(rec)
            print("done",i,role,b,rec["families"],*(round(rec[k],3)for k in ("seconds","elapsed","cfl")),
                  round(time.time()-start,2),flush=True)
    table(root/f"source{i}.csv",rows)
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    run(Path(home)/job,int(i))
