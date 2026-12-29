"""Independent simulation shards for calibrating an out-of-fit spatial decision.

A trajectory belongs to a single role. Match the pitch range without
exposing pitch, equations or any benchmark files to the simulated reader.
"""
import io
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from .aperture_source import model, sample, WIDTH, CORE, GAPS
from .frontier_source import Environment
from .budget import configure

ROLES=("reader","calibrate","policy","check")
KINDS=("SmoothWave","Scatter","Screen","Tracer","Driven","Thermal","Plumes","Advected")
BLOCKS=40
SAMPLES=32
COPIES=20
SIDE=256
ROWS=BLOCKS*SAMPLES*COPIES*3


def fields(env,i,slot):
    kind=i%len(KINDS)
    index=(i//len(KINDS)+slot)%5
    gap=(2,4,6,10,15)[index]
    if kind==0:return env.wave(gap,90,slot%3)
    if kind in (1,2):return env.obstacle(gap,kind-1)
    if kind in (3,7):return env.tracer((1,2,4,6,9)[index],32 if kind==3 else 82,slot%3)
    gap=(2,6,11,16,21)[index]
    if kind==4:return env.active(gap,48)
    return env.thermal(gap,kind-5)


def extract(u,g,seed,count=COPIES):
    b,t,w,h=u.shape
    assert t>=5 and h==w==SIDE and g in GAPS
    dev=u.device
    gen=torch.Generator(device=dev).manual_seed(seed)
    n=b*count
    def draw(m):
        return torch.randint(m,(n,1),generator=gen,device=dev)
    sites=model(g)[0]+list(CORE)
    assert (2*max(abs(z+.5)for xy in sites for z in xy)+1)*6<SIDE
    coords=torch.tensor(sites,device=dev)
    pitch=torch.tensor([1,1,2,3,4,6],device=dev)[draw(6)]
    x,y=[(draw(h)+a*pitch)%h for a in coords.T]
    times=draw(t-4)+torch.arange(5,device=dev)
    who=torch.arange(b,device=dev).repeat_interleave(count)[:,None,None]
    q=u[who,times[...,None],x[:,None],y[:,None]]
    y=q[:,4,-16:]-q[:,3,-16:]
    # Randomize the unit of elapsed time independently of the equation.
    dt=(torch.rand((n,1),device=dev,generator=gen)*4.6-4.).exp()
    v=q[:,:,:-16].flatten(1)
    return sample(v,y,dt,g,seed+2,noise=bool(seed%2))


def seed_for(stage,slot,i):
    assert stage in range(len(ROLES)) and slot in range(8) and i in range(BLOCKS)
    return 3251000000+stage*1000000+slot*100000+i*300


@torch.no_grad()
def write(folder,slot,stage):
    role=ROLES[stage]
    source=folder/f"{role}{slot}.npy"
    proof=source.with_suffix(".json")
    if not proof.exists():
        rows=[]
        for i in range(BLOCKS):
            seed=seed_for(stage,slot,i)
            env=Environment(seed,SAMPLES,SIDE,"cuda")
            u=fields(env,i,slot)
            assert u.shape[0]==SAMPLES and torch.isfinite(u).all() and u.abs().max()<200.,(i,seed)
            for j,g in enumerate(GAPS):
                rows.append(extract(u,g,seed+10+40*j+(i//8+slot+stage)%2))
            del u,env
            if i%8==7:print("block",role,i,flush=True)
        data=torch.cat(rows)
        assert data.shape==(ROWS,WIDTH) and torch.isfinite(data).all()
        buffer=io.BytesIO()
        np.save(buffer,data.cpu().numpy(),allow_pickle=False)
        ar.write(source,buffer.getvalue())
        ar.put(proof,dict(sha=ar.stamp(source),slot=slot,stage=stage,role=role,rows=ROWS,
                          seeds=[seed_for(stage,slot,i)for i in range(BLOCKS)]))
    verify(folder,slot,stage)
    print("stored",slot,role,ROWS,flush=True)


def verify(folder,slot,stage):
    f=folder/f"{ROLES[stage]}{slot}.npy"
    m=ar.get(f.with_suffix(".json"))
    assert m==dict(sha=ar.stamp(f),slot=slot,stage=stage,role=ROLES[stage],rows=ROWS,
                   seeds=[seed_for(stage,slot,i)for i in range(BLOCKS)])
    return f


def bank(folder,stage,device="cuda"):
    items=[torch.from_numpy(np.load(verify(folder,i,stage),allow_pickle=False)).to(device)for i in range(8)]
    data=torch.cat(items)
    assert data.shape==(8*ROWS,WIDTH)and torch.isfinite(data).all()
    return data


if __name__=="__main__":
    folder,slot=sys.argv[1:3]
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.45)
    for stage in range(len(ROLES)):write(Path(folder),int(slot),stage)
    print("end",int(slot),flush=True)
