"""Single-source training examples for the H69 transfer experiment.

A seed fixes both the synthetic episodes and the common action permutation.
No model sees a synthetic family label or any of the evaluation archives.
"""
import torch,sys,time
from pathlib import Path
import numpy as np
from reach53 import archive as ar
from reach53.aperture import GAPS
from reach53.budget import configure
from . import world69 as sim
from .registry import save
from .grid68 import source_book
from .history67 import indices

TRAIN="scenes69a"
UNIT=1.e-20


def packets(q,idx,g):
    v=q[:,idx]
    scale=v.abs().amax(-1,True)
    scale=torch.ldexp(torch.ones_like(scale),torch.frexp(scale).exponent)
    code=torch.arange(6,device=q.device)[None,:,None]+GAPS.index(g)*6
    a=torch.ones_like(scale)
    return torch.cat((v/scale,code*a,a),2),scale


def energy(z):return z.square().mean(-1,True).clamp_min(1.e-38).sqrt()


def meanfree(z):return z-z.mean(-1,True)


def differ(v,plan):
    now,prev=indices(plan)
    x=v[...,now.tolist()]
    t=x-v[...,prev.tolist()]
    q=v[...,:27].reshape(*x.shape[:-1],3,9)
    cur=q[...,2,:]-2.*q[...,1,:]+q[...,0,:]
    return t,meanfree(x-x[...,:1]),cur


def masks(v):
    # All three representations are equivariant to sign and to changes
    # of sensor units. The global slope remains available in the scales.
    t,x,c=v
    u=energy(t)
    r=energy(x)
    s=energy(c)
    base=(u*u+.0001*r*r+.04*s*s).sqrt().clamp_min(UNIT)
    return (base,torch.cat((meanfree(t),t*.25),-1),x,meanfree(c))


def signalf(v):
    u,t,x,c=masks(v)
    def norm(a,w):
        return a/(a.square().sum(-1,True)+w*w).sqrt()
    return u,tuple(norm(q,u*.004)for q in (t,x,c))


def raw(role,home,g,slot,k,device):
    d=sim.folder(home,role,slot,g)
    kind=sim.KINDS[k]
    doc=ar.get(d/"bank.json")[kind]
    assert doc==ar.get(d/(kind+".json")) and doc["seed"]==sim.salt(role,slot,g,k)
    p=ar.load(d/(kind+".npz"),doc["sha"])
    assert set(p)=={"h","q","y"}
    assert len(p["h"])==sim.COUNTS[sim.ROLES.index(role)]
    return tuple(torch.as_tensor(p[k],device=device)for k in ("h","q","y")),doc["sha"]


def gather(h,g):
    ref,x,y=source_book("Cavity",g)
    assert h.size(-1)==len(ref)
    x=torch.tensor(x,device=h.device)
    y=torch.tensor(y,device=h.device)
    s=h[:,x]
    r=h[:,y]
    return s,r[:,:,1]-r[:,:,0]


def record(home,slot,role,g,k):
    path=home/TRAIN/role/str(slot)/str(g)/(sim.KINDS[k]+".json")
    meta=ar.get(path)
    assert meta["g"]==g and meta["slot"]==slot and meta["k"]==k and meta["role"]==role
    assert meta["raw"]==ar.get(sim.folder(home,role,slot,g)/"bank.json")[sim.KINDS[k]]["sha"]
    return meta,path.with_suffix(".npz")


def count(role):return sim.COUNTS[sim.ROLES.index(role)]


def draw(role,slot,g,k,n):
    rng=np.random.default_rng(sim.salt(role,slot,g,k)+910000000)
    return rng.permutation(np.arange(n)%6)


@torch.no_grad()
def extract(home,slot,role,g,k,device):
    path=home/TRAIN/role/str(slot)/str(g)/(sim.KINDS[k]+".json")
    if not path.exists():
        begin=time.monotonic()
        (h,q,y),rawhash=raw(role,home,g,slot,k,device)
        n=len(h)
        ix=torch.tensor(sim.locations(g)[2],device=device)
        packet,scale=packets(q,ix,g)
        assert torch.equal(packet[:,:,:75]*scale,q[:,ix])
        a=draw(role,slot,g,k,n)
        # Keep original physical units for paired decision comparisons.
        # The packed single-purchase training rows never include other actions.
        row=np.arange(n)
        paid=packet[row,a]
        target=y/scale[row,a]
        buf=dict(z=paid.cpu().numpy(),y=target.cpu().numpy(),action=a.astype("u1"))
        key=save(path.with_suffix(".npz"),**buf)
        ar.put(path,dict(sha=key,raw=rawhash,g=g,k=k,slot=slot,role=role,
             n=n,action=ar.sha(buf["action"].tobytes()),seconds=time.monotonic()-begin))
    doc,file=record(home,slot,role,g,k)
    assert doc["sha"]==ar.stamp(file)
    return doc


def stages(home,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    root=home/TRAIN/str(slot)
    cert={}
    for role in sim.ROLES:
        for g in sim.GAPS:
            for k,kind in enumerate(sim.KINDS):
                q=extract(home,slot,role,g,k,"cuda")
                cert[f"{role}/{g}/{kind}"]=q["sha"]
                print("complete",slot,role,g,kind,q["sha"][:10],flush=True)
    ar.put(root/"proof.json",cert)
    print("end",slot,flush=True)


def examples(home,slot,role="fit",device="cuda",offsets=(0,1,2,3)):
    parts=[]
    sources=[]
    for offset in offsets:
        j=(slot+offset)%8
        for g in sim.GAPS:
            for k in range(len(sim.KINDS)):
                doc,file=record(home,j,role,g,k)
                z=ar.load(file,doc["sha"])
                assert set(z)=={"z","y","action"}
                assert np.array_equal(z["action"],draw(role,j,g,k,len(z["z"])))
                assert np.array_equal(z["z"][:,75],GAPS.index(g)*6+z["action"])
                parts.append(torch.tensor(np.column_stack((z["z"],z["y"])),device=device))
                sources.append((j,g,k,doc["sha"],doc["raw"]))
    z=torch.cat(parts)
    assert z.shape==(len(offsets)*2*len(sim.KINDS)*count(role),93)
    return z,sources


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    assert job==TRAIN
    stages(Path(home),int(i))
