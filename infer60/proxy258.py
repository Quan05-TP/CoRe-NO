"""H258. Per-trajectory target-shaped response validation.

Use twenty small exterior experiments to learn error correlation. Every
proxy patch and predictor input was recorded before either request. No
reliance on global exchangeability across test cases is required to run
this rule. Proxy transfer is an assumption to be measured.
"""
from functools import lru_cache
import torch,numpy as np
from . import features254 as f,layout74 as l
from .design80 import rms,ctr
D=torch.double
NU=1.e-5
KINDS=("Gaussian","Increments","Fractional","Anisotropic")
WIDTH=(1.5,3.,4.5,5.5,6.8,8.,9.8,12.,15.,20.)
NAMES=("Blend","Simple","QP","Diag","Gradient","Signed","Tangential","Spatial","Plain","Shrink",
       "Recent","Transferred","Prequential","CV","Cut","Mean","Orientation","Zero")
TAG=("hold","minimum","energy","strength","clock","rough","conflict","rise","dispersion","ratio","cv","width")


@lru_cache(None)
def library(device):
    geo=f.w.details(device,64)
    oi,oj=geo[1],geo[2]
    ix=geo[4][388:,388:]
    k=2.*np.pi*torch.fft.fftfreq(64,device=device,dtype=D)
    x,y=torch.meshgrid(k,k,indexing="ij")
    norm=x*x+y*y
    shape=[]
    labels=[]
    for name in KINDS:
        for width in WIDTH:
            scale=-.5*norm*width**2
            v=scale.exp()
            if name=="Increments":v=v*norm
            if name=="Fractional":v=(1.-scale*.5).pow(-3.6)
            if name=="Anisotropic":
                for i in range(4):
                    q=(x*np.cos(i*np.pi/4.)+y*np.sin(i*np.pi/4.)).square()
                    shape.append(v*q)
                    labels.append((name,width))
            else:
                shape.append(v)
                labels.append((name,width))
    v=torch.stack(shape)
    v[:,0,0]=0.
    v[:,32,:]=0.
    v[:,:,32]=0.
    prior=v/v.sum((1,2),True)
    cov=torch.fft.ifft2(prior,norm="forward").real.flatten(1)[:,ix]
    K=cov[:,:33,:33]+NU*torch.eye(33,device=device,dtype=D)
    q,mu=f.w.spec.factor(K)
    coef=cov[:,33:,:33]@q+mu[:,None]
    w=coef@torch.ones(33,device=device,dtype=D)
    assert float((w-1.).abs().max())<1.e-6
    press=q/q.diagonal(dim1=-1,dim2=-2)[:,:,None]
    grid=[0.]
    filters=[torch.zeros_like(coef[0])]
    deletion=[torch.eye(33,device=device,dtype=D)-1./33.]
    for i,label in enumerate(labels):
        filters.append(coef[i])
        deletion.append(press[i])
        grid.append(label[1])
    F=torch.stack(filters)
    H=torch.stack(deletion)
    basis=f.r.dct(device)
    freq=torch.tensor(grid,device=device,dtype=D)
    return oi,oj,F,H,basis,freq


def frank(G,iters=32):
    # Solve min w^T G w on the probability simplex, starting from
    # the best single column. Exact line minimization along FW steps.
    d=G.diagonal(dim1=-2,dim2=-1)
    w=torch.nn.functional.one_hot(d.argmin(-1),d.size(-1)).double()
    gather=lambda v,j:v.gather(-1,j)
    for j in range(iters):
        g=(G@w[...,None]).squeeze(-1)
        t=g.argmin(-1,True)
        cur=(g*w).sum(-1,True)
        cross=gather(g,t)
        gap=cur-cross
        direction=(cur+gather(d,t)-2.*cross).clamp_min(1.e-14)
        alpha=(gap/direction).clamp(0.,1.)
        u=torch.nn.functional.one_hot(t[...,0],d.size(-1)).double()
        w=w+alpha*(u-w)
    return w,gap[...,0]


def shrink(G,eps):
    diag=G.diagonal(dim1=-2,dim2=-1)
    a=diag
    return G+torch.diag_embed((a+diag[...,0:1]+.0001)*eps)


def signed(G):
    # Prediction zero is allowed. Fit signed regularized generalized
    # least-squares weights with sum one, enabling error cancellation.
    t=torch.linalg.solve(G,torch.ones_like(G[...,0])[...,None])[...,0]
    return t/t.sum(-1,True).clamp_min(1.e-10)


def solve(h,q):
    oi,oj,A,H,B,width=library(h.device)
    proxy,target=l.gather(h,14)
    old=proxy[:,:,0,oj].double()-proxy[:,:,0,oi].double()
    new=q[...,oj].double()-q[...,oi].double()
    b,m=new.shape[:2]
    scale=rms(ctr(old)).clamp_min(1.e-9)
    late=rms(ctr(new)).clamp_min(1.e-9)
    prior=torch.einsum("btk,mdk->btmd",ctr(old),A)
    y=ctr(target.double())
    err=ctr(prior-y[:,:,None])@B.T
    # Robust shared scale. Every direction keeps its physical sign.
    denom=scale+.15*rms(y)+.02*scale.mean(1,True)
    e0=err/denom[:,:,None,None]
    v=torch.einsum("btk,mdk->btmd",ctr(new),A)@B.T
    cv=rms(torch.einsum("btk,mdk->btmd",ctr(new),H))/late[:,:,None]
    weight=old.new_tensor([1.,2.,3.,4.,5.]).repeat(4)[None]
    time=weight/weight.sum()
    grain=lambda x:torch.einsum("btmi,btni->bmn",x,x)
    G=grain(e0*time[0,:,None,None].sqrt())
    U=grain(e0)/20.
    F=grain(e0[:,4::5])*.25
    idx=torch.tensor([0,3],device=h.device)
    early=grain(e0[:,torch.arange(20,device=h.device)%5<4])/16.
    tr=G.diagonal(dim1=-2,dim2=-1)
    ratio=late/scale.mean(1,True)
    diagonal=(tr+.00001).log()
    pooled=shrink(G,.045)
    w,gap=frank(pooled)
    q1,_=frank(shrink(G,.006))
    wu,_=frank(shrink(U,.09))
    wl,_=frank(shrink(F,.28))
    we,_=frank(shrink(early,.08))
    ws=signed(shrink(G,.25))
    wa=(diagonal*(-5.)).softmax(-1)
    wc=(-3.*(cv+.015).log()-1.3*diagonal[:,None]).softmax(-1)
    wp=(-4.*(cv+.015).log()).softmax(-1)
    # Signed, direction-dependent correction on only the leading modes.
    ef=e0[...,idx].permute(0,3,2,1)
    gg=ef@ef.mT/20.
    w2=signed(shrink(gg,.4))
    orient=ws[:,:,None].expand(-1,-1,15).clone()
    orient[:,:,idx]=w2.mT
    a=(orient[:,None]*v).sum(2)
    def evaluate(t):
        if t.ndim==2:t=t[:,None]
        return (t[...,None]*v).sum(2)
    ew=evaluate(w)
    sq=evaluate(q1)
    reg=evaluate(ws)
    ensemble=(.60*ew+.40*reg)
    mix=ew*.4+reg*.3+.3*evaluate(wc)
    # One rule only fits on the first four temporal windows per shift.
    cols=[mix,evaluate(wu),sq,evaluate(wa),a,reg,.55*a+.45*sq,ew,ensemble,.76*ensemble,
          evaluate(wl),evaluate(wc),evaluate(we),evaluate(wp),.44*reg+.56*evaluate(wa),
          v.mean(2),.65*a+.35*evaluate(wc),ew*0.]
    out=torch.stack(cols,2)@B
    scale0=tr[:,0].clamp_min(1.e-8)
    power=(w*(G@w[:,:,None])[...,0]).sum(1)
    gain=1.-power/scale0
    canceled=(w*tr).sum(1)-power
    raw=rms(ctr(out))/late[:,:,None]
    rise=((we[:,:,None].mT@F)@we[:,:,None]).flatten()/scale0
    rep=lambda t:t[:,None].expand_as(late)
    info=torch.stack([rep(power/scale0),rep(tr.min(1).values/scale0),late,rep(gain),rep(gap/scale0),
         rep(scale.mean(1)),rep(canceled/scale0),rep(rise),rep(ws.abs().sum(1)),ratio,cv.amin(2),rep(w@width)],-1)
    assert out.isfinite().all()and info.isfinite().all()
    return out,info
