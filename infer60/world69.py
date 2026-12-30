"""Synthetic experiments for learning from an earlier exterior history.

Separate source tasks (training, decision training, development). The rows of
a batch have independent laws. No target archive appears in these functions.
Only the costed sensor union and the final centered and full patches are saved.
"""
from pathlib import Path
import numpy as np
import torch
import sys
from reach53 import archive as ar
from reach53.budget import configure
from .registry import save
from .grid68 import source_book,layout,TARGET

KINDS=("Advect","Wave","Diffuse","Disperse","Decay","Drift","Stripe","Step",
       "Pulse","Saturate","Rough","Change")
GAPS=(14,4)
ROLES=("fit","choice","dev")
COUNTS=(4096,4096,384)
LANES=8
BATCH=128
M=96
ROOT="world69a"


def locations(g):
    ref,x,y=source_book("Cavity",g)
    a=layout("Cavity",g)
    z=np.concatenate((a.reshape(-1,3),TARGET))
    paid,code=np.unique(z[:450],axis=0,return_inverse=True)
    q=np.concatenate((paid,TARGET))
    ix=code.reshape(6,75)
    iy=np.arange(len(paid),len(q)).reshape(2,16)
    assert np.array_equal(q[ix],a) and np.array_equal(q[iy].reshape(32,3),TARGET)
    assert set(iy.flat).isdisjoint(ix.flat)
    return ref,q,ix,iy


def geometry(g,device):
    ref,q,ix,iy=locations(g)
    coords=np.concatenate((ref,q))
    xy,j=np.unique(coords[:,:2],axis=0,return_inverse=True)
    t=coords[:,2].copy()
    t[len(ref):]+=24
    special=torch.tensor(np.stack((j,t),1),device=device)
    return (torch.tensor(xy,dtype=torch.float32,device=device)+.5,special,
        len(ref),torch.tensor(ix,device=device),torch.tensor(iy,device=device))


def salt(role,slot,g,k):
    assert role in ROLES and slot in range(LANES)and g in GAPS and k in range(len(KINDS))
    return 6920000000+1000000*ROLES.index(role)+10000*slot+100*g+k


@torch.no_grad()
def render(gen,coords,k,n=BATCH,m=M):
    xy,indices,h,ix,iy=coords
    device=xy.device
    def u(a=0.,b=1.,r=1):
        return torch.rand((n,r),generator=gen,device=device)*(b-a)+a
    def normal(r=1):return torch.randn((n,r),generator=gen,device=device)
    def log(a,b,r=1):return u(np.log(a),np.log(b),r).exp()
    def choose(p):return u()<p
    def randangle(r=1):return u(-np.pi,np.pi,r)
    # One time coordinate is shared by all actions, including the pilot.
    t=torch.arange(25,dtype=xy.dtype,device=device)[None,:]
    onset=log(4.,225.).floor()
    t=torch.where(t>=20.,t+onset,t)
    assert 0<=k<len(KINDS)
    # Spectra range from narrow-band to scale mixtures. An episode can
    # be genuinely low rank or contain a broad band of interacting modes.
    orient=randangle()
    angle=randangle(m)
    band=log(.009,1.45)
    width=u(.04,1.55)
    rho=band*(width*normal(m)).clamp(-2.,2.).exp()
    ratio=log(.21,1.)
    kx=rho*(angle.cos()*orient.cos()-angle.sin()*ratio*orient.sin())
    ky=rho*(angle.cos()*orient.sin()+angle.sin()*ratio*orient.cos())
    kx,ky=kx.clamp(-3.,3.),ky.clamp(-3.,3.)
    w2=kx.square()+ky.square()
    rad=w2.sqrt().clamp_min(1.e-7)
    skew=log(.18,5.)
    diag=(kx*orient.cos()+ky*orient.sin()).square()
    other=(ky*orient.cos()-kx*orient.sin()).square()
    symbol=(skew*diag+other/skew).clamp_min(1.e-16)
    a=randangle()
    speed=log(.022,5.)
    doppler=(kx*a.cos()+ky*a.sin())*speed
    sign=normal(m).sign()
    rate=log(.0001,.32)
    random_phase=randangle(m)
    second=randangle(m)
    power=log(.20,1.)
    nm=torch.where(choose(.25),u(1.,9.).floor(),u(24.,m+1.).floor())
    keep=torch.arange(m,device=device)[None]<nm
    weight=(normal(m)*keep)/(1.+rho/band)**power
    weight=weight/weight.square().sum(1,True).clamp_min(1.e-20).sqrt()
    if k==0:
        freq=doppler
        damping=.0*rad
    elif k==1:
        freq=speed*sign*symbol.sqrt()
        damping=rate*.05*symbol
    elif k==2:
        freq=rad*0.
        damping=log(.0025,2.)*symbol
    elif k==3:
        freq=speed*sign*symbol.pow(u(.82,1.55))
        damping=rate*.08*rad
    elif k==4:
        freq=doppler*u(0.,.15)
        damping=log(.0005,.29)*symbol.pow(u(.15,1.5))+.02*rate
    elif k==5:
        freq=doppler+u(-.25,.25,m)*rad*speed
        damping=rate*.15*symbol
    elif k==6:
        freq=(symbol-1.)*rate*.55
        damping=rate*(symbol-u(.01,1.)).square()*.2
    elif k==10:
        freq=normal(m)*speed*.4
        damping=rate*.02*rad
    elif k==11:
        freq=doppler
        damping=rate*.10*symbol
    else:
        freq=doppler+normal(m)*rate
        damping=rate*.03*symbol
    phase=torch.stack((kx,ky),-1)@xy.T
    # A stationary component mixes standing and traveling trajectories.
    phi=phase+random_phase[...,None]
    stand=choose(.4) if k in (1,3) else choose(.07)
    v0=second*stand
    tau=freq[...,None]*t[:,None,:]
    if k==11:
        # A future dispersion and phase change invisible in the support.
        dt=(t-t[:,20:21]+.5).clamp_min(0.)[:,None,:]
        tau=tau+dt*(sign*speed*symbol.sqrt()-freq)[...,None]
    tau=tau+v0[...,None]
    decay=(-damping[...,None]*t[:,None,:]).exp()
    mag=(weight[...,None]*decay)
    odd=torch.where(stand[...,None],torch.zeros_like(mag),mag)
    u0=phi.cos().transpose(1,2)@(mag*tau.cos())+phi.sin().transpose(1,2)@(odd*tau.sin())
    # A common static field, a slow trend and a changing mean can be
    # much larger than the informative, spatially varying increments.
    x,y=xy.T[:,None,:,None]
    time=t[:,None]
    if k in (7,8):
        width=log(.25,9.)[:,:,None]
        tt=time-(choose(.58)*t[:,-1:])[:,:,None]
        if k==7:
            d=x*a.cos()[:,:,None]+y*a.sin()[:,:,None]
            z=y*a.cos()[:,:,None]-x*a.sin()[:,:,None]
            p=(d+z.square()*u(-.03,.03)[:,:,None]-speed[:,:,None]*tt+
                u(-40.,40.)[:,:,None])/width
            wave=p.tanh()
        else:
            d=(x-u(-24.,24.)[:,:,None]).square()+(y-u(-24.,24.)[:,:,None]).square()
            p=(d.sqrt()-u(0.,36.)[:,:,None]-speed[:,:,None]*tt)/width
            wave=(1.+p.square()).reciprocal()*(p*log(.08,4.)[:,:,None]).cos()
        u0=wave+log(.0001,.4)[:,:,None]*u0
    if k in (6,9):
        u0=torch.tanh((u0+normal()[:,:,None]*.5)*log(.6,8.)[:,:,None])
    if k==10:
        u0=u0+log(.001,.6)[:,:,None]*torch.randn(u0.shape,generator=gen,device=device)
    if k==11:
        loc=((x-u(-7.,7.)[:,:,None]).square()+(y-u(-7.,7.)[:,:,None]).square()).sqrt()
        bump=(1.-loc/log(.8,9.)[:,:,None]).relu().square()
        u0=u0+normal()[:,:,None]*bump*(time-t[:,-1:,None]+1.).relu()
    static=log(.0005,1.)[:,:,None]*normal()[:,:,None]*u0[:,:,:1]
    offset=normal()[:,:,None]*.53+time*log(.000001,.003)[:,:,None]*normal()[:,:,None]
    raw=(u0+offset+static)*log(.006,25.)[:,:,None]*normal().sign()[:,:,None]
    v=raw[:,indices[:,0],indices[:,1]]
    # Corrupt only exterior measurements, exactly once per distinct address.
    noise=torch.randn(v.shape,generator=gen,device=device)
    z=v+noise*v[:,:h].std(1,keepdim=True)*log(1.e-7,.006)*choose(.42)
    support=z[:,:h]
    packet=z[:,h:-32]
    assert packet.size(1) in (187,171)
    q=v[:,h:][:,iy]
    label=q[:,1]-q[:,0]
    return support,packet,label


def folder(home,role,slot,g):return home/ROOT/role/str(slot)/str(g)


def generate(home,role,slot,g,device="cuda"):
    n=COUNTS[ROLES.index(role)]
    coord=geometry(g,device)
    path=folder(home,role,slot,g)
    records={}
    assert n%BATCH==0
    for k,kind in enumerate(KINDS):
        stamp=salt(role,slot,g,k)
        gen=torch.Generator(device=device).manual_seed(stamp)
        f=path/(kind+".npz")
        doc=f.with_suffix(".json")
        if not doc.exists():
            data=[render(gen,coord,k)for _ in range(n//BATCH)]
            h,q,y=[torch.cat(r)for r in zip(*data)]
            assert h.shape==(n,coord[2])and q.shape==(n,len(locations(g)[1])-32) and y.shape==(n,16)
            assert all(z.isfinite().all() for z in (h,q,y))
            sha=save(f,h=h.cpu().numpy(),q=q.cpu().numpy(),y=y.cpu().numpy())
            ar.put(doc,dict(sha=sha,seed=stamp,n=n,kind=kind,g=g,role=role,slot=slot))
        v=ar.get(doc)
        assert v==dict(sha=ar.stamp(f),seed=stamp,n=n,kind=kind,g=g,role=role,slot=slot)
        records[kind]=v
        print("complete",slot,g,role,kind,v["sha"][:12],flush=True)
    ar.put(path/"bank.json",records)


def run(home,slot):
    configure()
    assert torch.cuda.device_count()==1 and slot in range(8)
    assert "A800"in torch.cuda.get_device_name()
    for role in ROLES:
        for g in GAPS:generate(home,role,slot,g)
    print("end",slot,flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    assert job==ROOT
    run(Path(home),int(i))
