"""Portable source generator for the exterior-pressure quartet.

The source law is continuum25.quartet.wave_quartet. The fourth-order
interior stencil, second-order neighbor layer and Mur boundary are the
reference scheme in observatory.h19.wave. The CUDA graph alternative
runs the same operations at fixed shapes without importing CuPy.
"""
import math
import numpy as np
import torch


MAX_SPEED=1.85


def wave_quartet(layer,n,b,seed,device):
    g=torch.Generator(device=device).manual_seed(seed)
    def rand(*tail):
        return torch.rand(b,*tail,generator=g,device=device)
    def integer(a,z):
        return torch.randint(a,z,(b,1,1),generator=g,device=device)
    t=(torch.arange(n,device=device)+.5)*20./n
    x=t[None,:,None]
    y=t[None,None,:]
    def source(i,j,s):
        return torch.exp(-.5*(((x-i)/s).square()+((y-j)/s).square()))
    margin=2. if layer else 3.25
    count=integer(2,6 if layer else 7)
    base=torch.zeros(b,n,n,device=device)
    locations=[]
    for k in range(6):
        a,h=(margin+(20-2*margin)*rand(2,1,1)).unbind(1)
        s=(.66+.88*rand(1,1)) if layer else (.38+1.15*rand(1,1))
        if layer:
            for _ in range(8):
                ok=torch.ones_like(a,dtype=torch.bool)
                for i,j,w in locations:
                    ok=ok&((a-i).square()+(h-j).square()>(1.28*(s+w)).square())
                u,v=(margin+(20-2*margin)*rand(2,1,1)).unbind(1)
                a,h=torch.where(ok,a,u),torch.where(ok,h,v)
            locations.append((a,h,s))
        base.add_((k<count)*source(a,h,s))
    if layer:
        size=integer(3,7)
        c=.40+.46*rand(6,1,1)
        speed=c[:,0].expand_as(base)
        freq=torch.arange(1,11,dtype=torch.float32,device=device)
        w=torch.sin(np.pi*.1*freq[:,None]*t)/freq[:,None]
        for j in range(1,6):
            f=rand(1,10)@w
            f=f/f.abs().amax(2,keepdim=True).clamp_min(1.e-5)
            frontier=(j+(rand(1,1)-.5)*.35+.28*f)*20/size
            speed=torch.where((x>frontier)&(j<size),c[:,j],speed)
        cut=18
        base=base/base.amax((1,2),keepdim=True)
    else:
        speed=.485+.32*rand(1,1)
        for i,j in ((5,5),(5,15),(15,5),(15,15)):
            a,h=(12.5*(rand(2,1,1)-.5)).unbind(1)
            speed=speed+(.27+.40*rand(1,1))*source(i+a,j+h,20*(1+rand(1,1))/12)
        cut=13
    # Cross slowness and wavelength. The sign of a local speed change
    # is independent of the broadband source and background law.
    i,j=(4.+12.*rand(2,1,1)).unbind(1)
    centers=source(i,j,1.45+1.4*rand(1,1))
    delta=(.06+.18*rand(1,1))*centers
    gain=torch.exp(delta[:,None]*torch.tensor([-1.,1.],device=device)[None,:,None,None])
    c=(speed[:,None]*gain).clamp(.26,1.84)
    speed=torch.stack([c,c],1).reshape(-1,n,n)
    # Perturb only the fine part, maintaining a common incident field.
    smooth=torch.nn.functional.avg_pool2d(base[:,None],n//10*2+1,1,n//10)[:,0]
    u=torch.stack([base,.70*base+.30*smooth],1)
    u=u[:,:,None].expand(-1,-1,2,-1,-1).reshape(-1,n,n).contiguous()
    return u,speed.contiguous(),cut


def weights(n):
    x = np.arange(n)
    s = np.arange(20)[:,None]*n/20
    return (np.minimum(x+1,s+n/20)-np.maximum(x,s)).clip(0)/(n/20)


def area(n,device):
    return torch.from_numpy(weights(n).astype("f4")).to(device)


def substeps(n,interval):
    return int(math.ceil(MAX_SPEED*interval*n/(20*.53)))


def laplace(a):
    # This reference is independent of the CUDA implementation.
    def axis(dim):
        v=a.transpose(2,dim)
        d=torch.diff(v,n=2,dim=2)
        out=torch.cat([d[:,:,:1],d[:,:,1:-1]-torch.diff(d,n=2,dim=2)/12,d[:,:,-1:]],2)
        return out.transpose(2,dim)
    return axis(1)[:,:,1:-1]+axis(2)[:,1:-1]


def reference(p,q,r,init=False):
    if init:y=p.clone()
    else:y=2*p-q
    t=.5 if init else 1.
    y[:,1:-1,1:-1]+=t*r[:,1:-1,1:-1].square()*laplace(p)
    def side(s,k,u,v):
        rs=r[:,s,k]
        y[:,s,k]=p[:,u,v]+(rs-1)/(rs+1)*(y[:,u,v]-p[:,s,k])
    inner=slice(1,-1)
    for i,j in ((0,1),(-1,-2)):
        side(i,inner,j,inner)
        side(inner,i,inner,j)
    for i,j in ((0,1),(-1,-2)):
        for s,k in ((0,1),(-1,-2)):
            y[:,i,s]=.5*(y[:,j,s]+y[:,i,k])
    return y


class Graph:
    def __init__(self,p,r):
        # Independent batched absorbing-boundary updates on a side
        # stream. The first step differs by a half time coefficient.
        self.p=torch.empty_like(p)
        self.q=torch.empty_like(p)
        self.r=torch.empty_like(r)
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        def leap():
            z=reference(self.p,self.q,self.r)
            self.q.copy_(self.p)
            self.p.copy_(z)
        with torch.cuda.stream(self.stream):
            self.p.copy_(p)
            self.q.zero_()
            self.r.copy_(r)
            for _ in range(3):leap()
        torch.cuda.current_stream().wait_stream(self.stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=self.stream):
            leap()

    def reset(self,p,r):
        self.q.copy_(p)
        self.r.copy_(r)
        self.p.copy_(reference(p,p,r,True))

    def step(self):
        self.graph.replay()
        return self.p


CACHE={}


def solver(p,speed,interval,check=False,refinement=1):
    bs,n,_=p.shape
    steps=refinement*substeps(n,interval)
    r=speed*(interval*n/(20.*steps))
    if float(r.max())>.531:raise ValueError("CFL")
    if p.device.type=="cuda":
        key=(n,bs,str(p.device),p.dtype)
        if key not in CACHE:CACHE[key]=Graph(p,r)
        g=CACHE[key]
        g.reset(p,r)
    old=None
    now=p
    count=0
    def step():
        nonlocal now,old,count
        if p.device.type=="cuda":
            nxt=g.p if count==0 else g.step()
            if check and count<6:
                expect=reference(now,old,r,count==0)
                torch.testing.assert_close(nxt,expect,atol=2.e-6,rtol=3.e-6)
                old,now=now,nxt.clone()
        else:
            nxt=reference(now,old,r,count==0)
            old,now=now,nxt
        count+=1
        return nxt
    return step,steps


def pressure(seed,layer,n,b,device="cuda",check=False):
    u,c,cut=wave_quartet(layer,n,b,seed,device)
    step,sub=solver(u,c,1.,check)
    a=area(n,device)
    history=[]
    for k in range(cut+3):
        if k>=cut-12:
            history.append(a@u@a.T)
        if k<cut+2:
            for _ in range(sub):
                u=step()
    return torch.stack(history,1).reshape(b,4,15,20,20)
