"""Training on disjoint lifetimes with correlated and independent sensors.

Generate values only on the union of sampled addresses. The simulator
is separate from all reserved physical systems. Full physical solutions
in the latter are never used for training or input scaling.
"""
from pathlib import Path
import sys,numpy as np,torch
from reach53.budget import configure,clock
from . import layout74 as l
from .registry import ar,save,SLOTS
from .world69 import KINDS,BATCH,M

ROOT="waves74a"
SEED=740664000
ROLES=("field","choice")
SIZE=2048
TOTAL=len(KINDS)*SIZE*len(l.GAPS)


def geometry(g,device):
    prev=l.past(g)[0]
    union,index=np.unique(l.array(g).reshape(-1,3),axis=0,return_inverse=True)
    loc=np.vstack((prev,np.vstack((union,l.TARGET))+np.array([0,0,28])))
    xy,j=np.unique(loc[:,:2],axis=0,return_inverse=True)
    assert len(set(map(tuple,loc)))==len(loc)and len(union)==171
    return (torch.tensor(xy,dtype=torch.float32,device=device)+.5,
        torch.tensor(np.stack((j,loc[:,2]),1),device=device),
        len(prev),torch.tensor(index.reshape(3,75),device=device),torch.tensor(loc,device=device))


def key(slot,role,g,k):return SEED+ROLES.index(role)*1000000+slot*10000+g*100+k


@torch.no_grad()
def render(gen,coords,k,n=BATCH,m=M):
    xy,indices,h,ix,addr=coords
    device=xy.device
    def u(a=0.,b=1.,r=1):
        return torch.rand((n,r),generator=gen,device=device)*(b-a)+a
    def normal(r=1):return torch.randn((n,r),generator=gen,device=device)
    def log(a,b,r=1):return u(np.log(a),np.log(b),r).exp()
    def choose(p):return u()<p
    def randangle(r=1):return u(-np.pi,np.pi,r)
    # One time coordinate is shared by all actions, including the pilot.
    t=torch.arange(29,dtype=xy.dtype,device=device)[None,:]
    onset=log(4.,225.).floor()
    t=torch.where(t>=26.,t+onset,t)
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
        dt=(t-t[:,26:27]+.5).clamp_min(0.)[:,None,:]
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
    # Independent instrument noise and nuisance patterns common to
    # an entire row or column of a single frame. The compiler never
    # tells the estimator which component changed the answer.
    mode=choose(.28)
    flip=choose(.5)
    line_noise=torch.randn((n,29,128),device=device,generator=gen)
    i,j,timeidx=addr.T
    group=torch.where(flip,i[None],j[None])+64
    row=line_noise[torch.arange(n,device=device)[:,None],timeidx[None],group]
    independent=torch.randn(v.shape,generator=gen,device=device)
    error=independent+row*log(.055,1.8)*mode
    mag=v[:,:h].std(1,keepdim=True)*torch.where(mode,log(.0003,.37),log(1.e-7,.012)*choose(.48))
    z=v+mag*error
    support=z[:,:h]
    packet=z[:,h:-32][:,ix]
    label=z[:,-16:].double()-z[:,-32:-16].double()
    # Simultaneous readings shared across designs are identical. Noise
    # is generated per observation, not per nominal action.
    assert packet.shape==(n,3,75)
    return support,packet,label


def file(home,i,role,g,k):
    assert role in ROLES and i in SLOTS and g in l.GAPS
    return home/ROOT/str(i)/role/(KINDS[k]+str(g)+".npz")


def fetch(home,i,role,g,k):
    f=file(home,i,role,g,k)
    doc=ar.get(f.with_suffix(".json"))
    assert doc["seed"]==key(i,role,g,k)and doc["n"]==SIZE
    v=ar.load(f,doc["sha"])
    return tuple(torch.as_tensor(v[s],device="cuda")for s in ("h","q","y"))


def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    begin=clock("cuda")
    for role in ROLES:
        for g in l.GAPS:
            geo=geometry(g,"cuda")
            for k,name in enumerate(KINDS):
                f=file(home,i,role,g,k)
                seed=key(i,role,g,k)
                gen=torch.Generator(device="cuda").manual_seed(seed)
                if not f.exists():
                    items=[render(gen,geo,k)for _ in range(SIZE//BATCH)]
                    h,q,y=[torch.cat(x)for x in zip(*items)]
                    assert h.shape==(SIZE,4060)and q.shape==(SIZE,3,75)
                    assert (q[:,:,:27]==q[:,:1,:27]).all()and y.shape==(SIZE,16)
                    sha=save(f,h=h.cpu().numpy(),q=q.cpu().numpy(),y=y.cpu().numpy())
                    ar.put(f.with_suffix(".json"),dict(n=SIZE,seed=seed,sha=sha))
                d=ar.get(f.with_suffix(".json"))
                assert d==dict(n=SIZE,seed=seed,sha=ar.stamp(f))
                print("complete",i,role,g,name,round(clock("cuda")-begin,2),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    assert job==ROOT
    run(Path(path),int(i))
