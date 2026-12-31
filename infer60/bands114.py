"""Spatial band recovery on opened systems, including one-step interventions."""
from pathlib import Path
import torch,sys,time,math
import numpy as np
from . import dev105 as a,resolve_dev88 as d,opened80 as o,operator105 as op
from . import bridge89 as b,history88 as nt,rule84 as r,controls85 as ctrl
from .registry import ar,table
from .design80 import ctr,rms


def masks(device="cpu"):
    freq=torch.arange(4,device=device)[:,None].double()
    s=((freq+.5)@freq.T*(torch.pi/4.)).cos()
    s=s/s.norm(dim=0)
    T=torch.kron(s.contiguous(),s.contiguous())
    ids=(freq+freq.T).flatten()
    idx=torch.stack((ids==1,ids==2,ids>=3),0)
    A=T*idx.double()[:,None]
    P=A@T.T
    I=torch.eye(16,device=device,dtype=T.dtype)
    torch.testing.assert_close(P.sum(0),I-1./16.)
    torch.testing.assert_close(P@P,P)
    return P


NAMES=("Slope","Curvature","Detail","Total")


def bands(pred,target):
    P=masks(pred.device)
    P=torch.cat((P,P.sum(0,True)),0)
    Y=ctr(target)
    Z=ctr(pred)
    energy=Y.square().sum().clamp_min(1.e-54)
    for k,proj in zip(NAMES,P):
        a=Y@proj
        b=Z@proj
        cos=(a[:,:,None]*b).sum((0,1,3))/(b.square().sum((0,1,3))*a.square().sum()).clamp_min(1.e-110).sqrt()
        norm=(b.square().sum((0,1,3))/a.square().sum().clamp_min(1.e-54)).sqrt()
        fraction=a.square().sum()/energy
        score=(b-a[:,:,None]).norm(dim=-1).sum((0,1))/a.norm(dim=-1).sum().clamp_min(1.e-27)
        yield k,dict(cosine=cos,amplitude=norm,score=score,energy=fraction.expand_as(norm))


def assemble(args,kn,core,views,charts):
    x,g,k,f,u,t=args
    unit=x[1][:,20:]
    raw,ds=b.evaluate(*args,charts)
    field=op.spatial(x,g,k,raw,ds,core,*kn,charts)
    base=field[0]
    obs=op.component(views,base)
    other=op.component(views,base,1)
    refs=[k[:,20:,ctrl.BASIC.index(z)].double()for z in ("Trace","Kriging")]
    refs.append(x[0][:,20:,0,4]*unit[...,None])
    cols=[obs,base,other,charts[:,20:],kn[0][:,20:,0],*refs]
    names=("H106","Fallback","NoState","Chart","Smooth","Trace","Kriging","CappedAKR")
    return names,ctr(torch.stack(cols,2))


@torch.no_grad()
def run(root,home,lane,count):
    start=time.time()
    torch.set_num_threads(1)
    rows=[]
    for j,(n,g,args,dc,y)in enumerate(d.setup(home)):
        if j%count!=lane:continue
        x=args[0]
        unit=x[1][:,20:]
        views=op.conditional(*a.load(home,n,g),unit,g)
        kn=d.tensors(home/"spectral102a"/f"{n}{g}.npz","pred","diag")
        core=r.solve(*x)[0]
        for slot in range(8):
            chart=nt.read(home/"history88a",n,g,slot,"time")
            names,z=assemble(args,kn,core,views,chart)
            for band,stats in bands(z,y):
                for i,model in enumerate(names):
                    rows.append(dict(panel=n,gap=g,slot=slot,arm=model,band=band,
                              **{k:float(t[i])for k,t in stats.items()}))
        print("done",n,g,len(rows),round(time.time()-start,2),flush=True)
    table(root/f"band{lane}.csv",rows)
    print("end",lane,flush=True)


if __name__=="__main__":
    name,home,i,t=sys.argv[1:]
    run(Path(name),Path(home),int(i),int(t))
