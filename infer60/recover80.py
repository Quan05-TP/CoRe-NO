"""Discrimination of propagation direction by history alone.

No test files are opened. True signed transport vectors are held out
from fitting. These are analytic mechanism checks rather than additional
public datasets. A null case draws counterpropagating modes.
"""
from pathlib import Path
import sys,time,torch
import numpy as np
from . import flow80 as f,sector80 as sec,layout74 as l,opened80 as dev
from .registry import table,ar

D=torch.double
SEEDS=(8015071,8015072,8015073,8015074,8015075,8015076,8015077,8015078)


def render(slot,g,device,mode="Travel",count=16,terms=128):
    gen=torch.Generator(device=device).manual_seed(SEEDS[slot])
    def u(n=1):
        return torch.rand((count,n),device=device,dtype=D,generator=gen)
    def gaussian():
        return torch.randn((count,terms),device=device,dtype=D,generator=gen)
    vector=torch.polar((.25+u()*1.55).squeeze(-1),u().squeeze(-1)*torch.pi*2)
    vx=torch.view_as_real(vector)
    width=torch.exp(u()*np.log(.48/.065)+np.log(.065))
    angle=u(terms)*torch.pi*2
    radius=width*(.36*gaussian()).clamp(-.72,.72).exp()
    k=torch.stack((angle.cos(),angle.sin()),-1)*radius[...,None]
    w=-(k*vx[:,None]).sum(-1)
    if mode=="Null":w=radius*torch.linalg.vector_norm(vx,dim=-1,keepdim=True)
    if mode=="Bend":w=w*(radius/width).square()
    loc=l.past(g)[0]
    coords=torch.tensor(np.vstack((loc,l.array(g)[0]+np.array([0,0,28]),
                                    l.TARGET+np.array([0,0,28]))),device=device,dtype=D)
    x=coords[:,:2]@k.transpose(-1,-2)
    t=coords[:,2:]*w[:,None]
    r1,r2,r3,r4=(gaussian()[:,None]for _ in range(4))
    if mode=="Null":
        field=(x.cos()*r1+x.sin()*r2)*t.cos()+(x.cos()*r3+x.sin()*r4)*t.sin()
    else:
        field=(x+t).cos()*r1+(x+t).sin()*r2
    values=(field.sum(-1)/terms**.5).float()
    h=values[:,:4060]
    q=values[:,None,4060:4135]
    y=values[:,None,-16:].double()-values[:,None,-32:-16].double()
    return h,q,y,vx,width[:,0]


@torch.no_grad()
def audit(out,slot,device="cpu",g=14,it=24):
    rows=[]
    for mode in ("Travel","Bend","Null"):
        h,q,y,v,r=render(slot,g,device,mode)
        field,errors,ref,var,meta=sec.scores(h,q,g,it)
        speed=torch.linalg.vector_norm(v,dim=-1)
        est=torch.linalg.vector_norm(meta[:,:2],dim=-1)
        cos=(v*meta[:,:2]).sum(-1)/(speed*est).clamp_min(1.e-32)
        a=dev.norm(dev.ctr(field[:,0,0,:,0]-y))
        scale=dev.norm(dev.ctr(y))[:,0]
        e=dev.norm(errors[:,0,0,:,0]).mean(-1)
        b=dev.norm(ref[:,0]).mean(-1)
        for j in range(len(h)):
            rows.append(dict(seed=slot,mode=mode,run=j,gap=g,it=it,
                        radius=float(r[j]),cos=float(cos[j]),v=float(speed[j]),pred=float(est[j]),
                        signed=float(meta[j,-1]),coherence=float(meta[j,-2]),
                        **{f"error{k}":float(a[j,k])for k in range(4)},target=float(scale[j]),
                        **{f"side{k}":float(e[j,k])for k in range(4)},external=float(b[j])))
        print(slot,mode,float(cos.mean()),float((cos>0).double().mean()),
              (a.sum(0)/scale.sum()).cpu().tolist(),flush=True)
    table(out/f"speed{slot}_{g}.csv",rows)


if __name__=="__main__":
    job,path,*args=sys.argv[1:]
    torch.set_num_threads(6)
    for i in range(8):
        for g in (14,4):audit(Path(job),i,g=g)
    print("end",flush=True)
