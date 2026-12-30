"""Label-free transductive features and disjoint, source-only training labels."""
import sys,numpy as np,torch
from pathlib import Path
from reach53.budget import configure,clock
from . import source74 as sim,bridge76 as a,book70 as b,layout74 as l,adapt74 as anchor
from .registry import ar,save,TICKS,SLOTS

ROOT="paths76a"
K=8
# code, pilot evidence, predicted costs (replay, spectral and hybrid),
# held-out performance on each exterior region aggregated over windows.
BEFORE=4+12+5+8*8
AFTER=BEFORE+12+2*K+K*K
TOTAL=AFTER+K*16
L=TOTAL+16+1
EPS=1.e-14


def invariant(f):
    return torch.cat((f[...,:6],f[...,6:7].abs(),f[...,7:]),-1)


def pilot(g,hist,free):
    risks,f,_=a.actions(g,hist,free)
    n,t=free.shape[:2]
    code=free.new_zeros(n,t,3,4)
    code[...,:3]=torch.eye(3,device=free.device)
    code[...,3]=(g-9.)/5.
    z=hist[1].flatten(-2)[:,None].expand(-1,t,-1,-1)
    inputs=torch.cat((code,invariant(f)[:,:,None].expand(-1,-1,3,-1),risks,z),-1)
    scale=a.rms(free[...,18:27].double()-free[...,9:18].double())
    return inputs.clamp(-6.,6.).float(),risks,scale[...,None].clamp_min(EPS)


def packet(g,hist,before,j,v,base):
    raw,f=a.features(g,hist,j,v)
    # Include zero and the frozen H53 physical prediction. No mixed-system
    # label, test-fitted normalization or oracle layout index.
    val=torch.cat((raw[...,:6,:],torch.zeros_like(base[...,None,:]),base[...,None,:]),-2)
    idx,pr=a.s.sensor(g,j)[1:]
    step=v[...,idx].double()-v[...,pr].double()
    unit=a.rms(step).clamp_min(EPS)[...,None]
    c=a.ctr(val)
    ss=a.rms(a.ctr(step)).clamp_min(EPS)
    field=val/unit[...,None]
    vec=c/ss[...,None,None]
    norms=a.rms(vec).asinh()
    dc=field.mean(-1).abs().asinh()
    gram=(vec@vec.transpose(-2,-1)/16.).asinh().flatten(-2)
    z=torch.cat((before[:,:,j],invariant(f),norms,dc,gram),-1).clamp(-6.,6.)
    return torch.cat((z,field.flatten(-2)),-1).float(),unit,raw


def process(h,v,y,g,net):
    hist=a.summarize(g,h)
    public,_,scale=pilot(g,hist,v[:,None,0,:27])
    out=[]
    for j in range(3):
        q=v[:,None,j]
        base=anchor.h53(net,q,g,j)
        z,u,_=packet(g,hist,public,j,q,base)
        out.append(torch.cat((z[:,0],y/u[:,0],u[:,0]/scale[:,0]),-1).float())
    return torch.stack(out,1)


@torch.no_grad()
def test(h,v,y,g,model):
    # Check both query independence and pre-purchase exclusion.
    one=process(h,v,y,g,model)
    w=v.clone()
    w[:,:,27:]*=-.75
    other=process(h,w,y,g,model)
    torch.testing.assert_close(one[...,:BEFORE],other[...,:BEFORE])
    rev=process(-h,-v,-y,g,model)
    torch.testing.assert_close(one[...,:AFTER],rev[...,:AFTER],atol=5.e-5,rtol=5.e-4)
    torch.testing.assert_close(one[...,AFTER:-1],-rev[...,AFTER:-1],atol=5.e-5,rtol=5.e-4)
    hist=a.summarize(g,h)
    u=v[:,None,0,:27]
    two=torch.cat((u,u*2.),1)
    z=pilot(g,hist,two)[0]
    torch.testing.assert_close(one[...,:BEFORE],z[:,0],atol=1.e-5,rtol=1.e-4)
    torch.testing.assert_close(z[:,0],z[:,1],atol=1.e-5,rtol=1.e-4)


def folder(home,i,role,t):
    assert role in sim.ROLES and t in TICKS and i in SLOTS
    return home/ROOT/str(i)/role/t


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    for role in sim.ROLES:
        for t in TICKS:
            model=b.replay.old_model(home,i,"SelfScale",t,"cuda")
            root=folder(home,i,role,t)
            info={}
            start=clock("cuda")
            for g in l.GAPS:
                for k,name in enumerate(sim.KINDS):
                    h,v,y=sim.fetch(home,i,role,g,k)
                    src=sim.file(home,i,role,g,k)
                    if k==0 and role=="field":test(h[:9],v[:9],y[:9],g,model)
                    f=root/src.name
                    if not f.exists():
                        val=torch.cat([process(*pack,g,model)for pack in zip(h.split(256),v.split(256),y.split(256))])
                        assert val.shape==(sim.SIZE,3,L)and val.isfinite().all()
                        sha=save(f,v=val.cpu().numpy())
                        ar.put(f.with_suffix(".json"),dict(file=sha,source=ar.stamp(src)))
                    card=ar.get(f.with_suffix(".json"))
                    assert card["source"]==ar.stamp(src)and card["file"]==ar.stamp(f)
                    info[f.name]=card
                    print("complete",i,role,t,name,g,round(clock("cuda")-start,2),flush=True)
            ar.put(root/"proof.json",dict(files=info,slot=i,role=role,clock=t,
                   layout=ar.stamp(Path(l.__file__)),paths=ar.stamp(Path(a.__file__)),
                   seconds=clock("cuda")-start))
    print("end",i,flush=True)


def load(home,i,role,t):
    root=folder(home,i,role,t)
    d=ar.get(root/"proof.json")
    assert d["layout"]==ar.stamp(Path(l.__file__))and d["paths"]==ar.stamp(Path(a.__file__))
    assert (d["slot"],d["role"],d["clock"])==(i,role,t)
    data=[]
    for g in l.GAPS:
        for k in range(len(sim.KINDS)):
            f=root/sim.file(home,i,role,g,k).name
            v=ar.load(f,d["files"][f.name]["file"])["v"]
            data.append(torch.as_tensor(v,device="cuda"))
    v=torch.cat(data)
    assert v.shape==(sim.TOTAL,3,L)
    return v


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    assert job==ROOT
    run(Path(path),int(i))
