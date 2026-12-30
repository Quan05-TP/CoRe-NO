"""Training features for the matched reading and design experiment."""
import sys,numpy as np,torch
from pathlib import Path
from reach53.budget import configure,clock
from . import source74 as sim,path74 as a,book70 as b,layout74 as l
from .registry import ar,save,TICKS,SLOTS

ROOT="paths74a"
L=a.TOTAL+16+1


def process(h,v,y,g,net):
    x,z=l.gather(h,g)
    fields=[]
    free=v[:,None,0,:27]
    for j in range(3):
        before,r,u,dc,base=a.encode(g,j,x[:,:,j],z,free,v[:,None,j],net)
        label=a.p.ctr(y[:,None])/u
        # The training target and policy loss use the exact same
        # positive unit conversion on every candidate in a packet.
        fields.append(torch.cat((r[:,0],label[:,0].float(),(u/base)[:,0].float()),-1))
    return torch.stack(fields,1)


def folder(home,i,role,t):
    assert role in sim.ROLES and t in TICKS and i in SLOTS
    return home/ROOT/str(i)/role/t


@torch.no_grad()
def test(h,v,y,g,model):
    # No cross-query pooling, no dependence of pre-purchase features
    # on the unobserved paid values, and explicit leave-corner-out fit.
    x,z=l.gather(h,g)
    free=v[:,None,0,:27]
    for j in range(3):
        past=x[:,:,j]
        o=v[:,None,j]
        one=a.encode(g,j,past,z,free,None,model)
        two=a.encode(g,j,past,z,free,o,model)
        torch.testing.assert_close(one,two[0],atol=8.e-5,rtol=8.e-4)
        w=o.clone()
        w[:,:,27:]=torch.randn_like(w[:,:,27:])
        both=a.encode(g,j,past,z,free.expand(-1,2,-1),torch.cat((o,w),1),model)
        torch.testing.assert_close(two[1],both[1][:,:1],atol=8.e-5,rtol=8.e-4)
        u=a.single(g,j,past,z,o,model)[0]
        zz=z.clone()
        zz[:,:5]*=-1.
        other=a.single(g,j,past,zz,o,model)[0]
        torch.testing.assert_close(u[:,:5],other[:,:5],atol=1.e-7,rtol=1.e-5)
        f=torch.randn(7,20,11,device=h.device,dtype=torch.double)
        t=torch.randn(7,20,16,device=h.device,dtype=torch.double)
        pred=a.maps(f,f[:,:1],t,.22)
        b=f[:,5:]
        d=torch.linalg.solve(b@b.transpose(-2,-1)/11+.22*torch.eye(15,device=h.device,dtype=torch.double),t[:,5:])
        torch.testing.assert_close(pred[:,:5],f[:,:5]@b.transpose(-2,-1)@d/11)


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
                        val=torch.cat([process(*pack,g,model)for pack in zip(h.split(128),v.split(128),y.split(128))])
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
