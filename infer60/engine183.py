"""H183. Project exterior innovations onto dynamically generated tangent directions."""
import torch,numpy as np
from . import engine180 as e
from .design80 import ctr,rms
from .network80 import keys
from .short170 import l
D=e.D
G=e.G
EPS=1.e-22
VIEW=("Base","Posterior","Current","Equal","Diagonal","HoldOnly","StepOnly","Half","NoMove",
      "Opposite","WrongClock","WrongSign","StateOnly","RatesOnly","NoLate","Naive","Unshrunk","Joint","SmoothPrior","NoiseModel","TimeWeight","Adaptive","LocalScore",
      "JointPhysical","ForwardOnly","Truncated","Predicted","HoldoutWeight","Response","CvRisk","Likely","Horizon",
      "LateOnly","HalfTime","Forecast","EqualRaw","CenterFlux","LowRank")
INFO=("family","hold","query","pair","pilot","age","fit","diffusion","strength","power","signal",
      "sine","cosine","initial","packet","second","rel","after","left","condition","step","clock_gap")


def infer(h,q,kind,c,init,data,first,refit=True):
    # A common, smooth initial manifold. Propagate at higher resolution than the fit.
    j=kind
    a=first
    d=data
    x=e.constrain(torch.cat([init,c],1),j)
    naive=x
    if j==2:
        x=e.refine(x,j,d,a,(1,2),16,6,3,1.e-8)
        x=e.refine(x,j,d,a,(1,2),32,16,3,1.e-8)
        x=e.refine(x,j,d,a,(1,),48,44,3,3.e-11)
        if refit:x=e.refine(x,j,d,a,(1,2),128,-1,2,1.e-11)
        step=-1
        size=128
    else:
        st=(1,1,6,1)[j]
        x=e.refine(x,j,d,a,(1,2),16,st,3,1.e-8)
        x=e.refine(x,j,d,a,(1,2,4,6,8),24,st,3)
        x=e.refine(x,j,d,a,(1,3,6,8),32,st,2,1.e-13)
        if refit and j==1:
            # The threshold is a numerical time-step criterion only.
            for mask,k in ((x[:,49]<=.18,1),(x[:,49]>.18,2)):
                if mask.any():x[mask]=e.refine(x[mask],j,d[mask],a[mask],(1,2,4,6,8),64,k,3,1.e-13)
        if refit and j==3:x=e.refine(x,j,d,a,(1,2,4,6,8),40,8,3,1.e-13)
        size=(32,64,128,40)[j]
        step=(1,2,-1,8)[j]
    return x,naive,size,step


def observe(x,j,size,steps):
    t=e.forward(x,j,(1,2,4,6,8,9,10,11,12,13,14,15,16,17,18),size,steps,slice(None))
    a=t[:,5:,388:]
    # Include temporal differences to improve the metric for the tangent solve.
    fields=torch.stack([a[:,:-2,:75],a[:,1:-1,:75],a[:,2:,:75]],-1)
    pos=torch.as_tensor(l.array(G)[0][:,2]+2,device=x.device)
    obs=fields[:,:,torch.arange(75,device=x.device),pos]
    delta=ctr(a[:,2:,75:]-a[:,1:-1,75:])
    return t[:,:7,:388],obs,delta


def state(x,j,size,steps):
    if j==1:
        vals=[]
        for v in (1,2):
            mask=(x[:,49]>.18)==(v==2)
            if not mask.any():continue
            item=observe(x[mask],j,size,v)
            if not vals:vals=[u.new_empty(len(x),*u.shape[1:])for u in item]
            for w,t in zip(vals,item):w[mask]=t
        return tuple(vals)
    return observe(x,j,size,steps)


def tangent(x,j,size,steps):
    b,m=x.shape
    # Work in scaled parameter coordinates. Recover all derivatives by batched
    # perturbations of initial coefficients and law coefficients.
    scale=(x.abs()+.01)*1.e-6
    eye=torch.eye(m,device=x.device,dtype=D)
    z=(x[:,None]+eye*scale[:,None,:]).flatten(0,1)
    values=state(x,j,size,steps)
    moved=state(z,j,size,steps)
    y=[]
    for u,v in zip(values,moved):
        J=(v.unflatten(0,(b,m))-u[:,None])/scale[:,:,None,None]
        y.append(J.permute(0,2,3,1))
    return values,y


def item(x,naive,j,data,q,fit,size,steps):
    dev=q.device
    n=q.size(1)
    (f,r,y),(H,R,Y)=tangent(x,j,size,steps)
    target=data[:,[0,1,3,5,7,8,9]]
    diff=target-f
    norm=rms(target.flatten(1)).clamp_min(EPS)
    held=rms(diff[:,-2:].flatten(1))/norm
    i,v=keys(G,dev)[-2:]
    def gather(a,indices):
        return a[torch.arange(len(a),device=dev)[:,None],indices]
    def packet(r):
        return r[...,v]-r[...,i],r[...,i[:9]]-r[...,:9]
    q=q.double()
    cur,pilot=packet(q)
    val,lag=packet(r)
    denom=rms(cur).clamp_min(EPS)
    e0=rms(q[:,:,None,9:]-r[:,None,:,9:])/rms(q).clamp_min(EPS)[...,None]
    e1=rms(cur[:,:,None]-val[:,None])/denom[...,None]
    e2=rms(pilot[:,:,None]-lag[:,None])/rms(pilot).clamp_min(EPS)[...,None]
    loss=e0+e1
    k=loss.argmin(-1)
    selected=lambda u:u.gather(-1,k[...,None])[...,0]
    y0=gather(y,k)
    wrong=gather(y,7-k)
    E=q-gather(r,k)
    A=gather(R,k)
    B=gather(Y,k)
    N=x.size(-1)
    eye=torch.eye(N,device=dev,dtype=D)
    hist=H.flatten(1,2)
    de=diff.flatten(1)
    G0=hist.transpose(-1,-2)@hist
    b0=hist.transpose(-1,-2)@de[...,None]
    scale=e.layout(dev)[3]
    reg=torch.cat([scale,torch.zeros(N-48,device=dev,dtype=D)])
    # Regularize the *change* of the missing state in its spatial-frequency norm.
    ridge=(reg.square()*1.e-10)[None]+G0.diagonal(dim1=-1,dim2=-2)*1.e-9+1.e-10
    def update(w=24.,weight=1.,block="all",diagonal=False):
        g=weight*G0[:,None]+w*(A.transpose(-1,-2)@A)
        rhs=weight*b0[:,None]+w*(A.transpose(-1,-2)@E[...,None])
        g=g+torch.diag_embed(ridge[:,None])
        if diagonal:g=torch.diag_embed(g.diagonal(dim1=-1,dim2=-2))*N
        if block=="state":g,rhs,zz=g[...,:48,:48],rhs[...,:48,:],B[...,:48]
        elif block=="law":g,rhs,zz=g[...,48:,48:],rhs[...,48:,:],B[...,48:]
        else:zz=B
        dx=torch.linalg.solve(g,rhs)
        add=(zz@dx)[...,0]
        if block=="all" and not diagonal and w==24. and weight==1.:
            residual=rms(E-(A@dx)[...,0])/rms(E).clamp_min(EPS)
            risk=(B*torch.linalg.solve(g,B.transpose(-1,-2)).transpose(-1,-2)).sum((-1,-2)).clamp_min(0.).sqrt()/4.
            cond=g.diagonal(dim1=-1,dim2=-2).amax(-1)/g.diagonal(dim1=-1,dim2=-2).amin(-1).clamp_min(EPS)
            return add,residual,risk,cond,dx
        return add
    add,after,risk,cond,dx=update()
    def restrict(a):
        ratio=rms(a)/(.45*rms(y0)+.00001*denom).clamp_min(EPS)
        return a/ratio.clamp_min(1.)[...,None]
    move=restrict(add)
    alt=y0+move
    # Balance the current and historical measurement models by predictive
    # ratio. Quantization errors are measured in field units.
    qnorm=rms(q).clamp_min(EPS)
    gate=(rms(E)/qnorm).clamp_min(2.e-8)
    late=rms(diff[:,-2:].flatten(1))[:,None].clamp_min(2.e-8)
    contrast=torch.cat((A[:,:,v]-A[:,:,i],A[:,:,i[:9]]-A[:,:,:9]),2)
    u0=torch.cat([E[:,:,v]-E[:,:,i],E[:,:,i[:9]]-E[:,:,:9]],2)
    # The data-informed continuation directions use actual posterior noise
    # and a separate discrepancy on exterior late-time increments.
    hc=hist.unflatten(1,(7,388))
    hist_change=hc[:,[1,5,6]]-hc[:,[0,4,5]]
    change=diff[:,[1,5,6]]-diff[:,[0,4,5]]
    def normal(m,r):
        T=m.transpose(-1,-2)
        return T@m,T@r[...,None]
    A0,b00=normal(A,E)
    Ac,bc=normal(contrast,u0)
    Hc,C0=normal(hist_change.flatten(1,2),change.flatten(1))
    Hc=Hc[:,None]
    C0=C0[:,None]
    # Temper statistically unsupported coefficients by the covariance
    # of a smooth latent field. The change is penalized around the prior
    # mean of zero only for the high-order initial harmonics.
    def step(w,t,v0,z0,wprior=0.,cut=0.):
        z=w*A0+t*Ac+v0*G0[:,None]+z0*Hc
        b=w*b00+t*bc+v0*b0[:,None]+z0*C0
        shrink=wprior*reg.square()
        g=z+torch.diag_embed(shrink+ridge[:,None]*.01)
        b=b-(shrink*x[:,None,:])[...,None]
        if cut>0:
            a,V=torch.linalg.eigh(g)
            dx=V@((V.transpose(-1,-2)@b)/a.clamp_min(cut*a[...,-1:])[...,None])
        else:dx=torch.linalg.solve(g,b)
        return (B@dx)[...,0],dx[...,0]
    nn=(late/rms(E).clamp_min(2.e-8)).square().clamp(.05,120.)
    sig=(late/(rms(x[:,:48])[:,None].clamp_min(.03)*8.)).square().clamp(1.e-15,1.e-5)
    def ex(w):return w[...,None,None]
    f0,du=step(1.,0.,1.,0.,1.e-14)
    a1,ds=step(1.,0.,1.,0.,sig[...,None])
    a2,_=step(ex(nn),0.,1.,0.,sig[...,None])
    a3,_=step(4.,8.,1.,4.,1.e-13)
    # Reassess relative noise for the last reading and the derivative.
    # A sharp front with large growth in derivative residuals needs a
    # different trust region than a smooth source-driven response.
    ratio=selected(e1).clamp_min(1.e-8)/gate
    lam=(gate/(held[:,None]+1.e-8)).clamp(.1,50.)
    w=(1.+ratio.square())*lam
    pre=(1./(1.+w)).clamp(.0001,1.)
    a4,du4=step(1.,.2,ex(pre),.5*ex(pre),1.e-14)
    a5,df=step(1.,.5,.00001,.0001,1.e-13)
    a6,_=step(1.,0.,1.,0.,1.e-16,1.e-8)
    a7,_=step(2.,0.,.15,.15,1.e-11)
    a8,_=step(1.,0.,ex((rms(E)/late).square().clamp(.001,100.)),0.,1.e-13)
    # Compare joint sensitivity to historical constraint weighting
    # and to the perturbation of the current packet in response space.
    # Compare the projected directions on split input groups.
    fast=a5
    smooth=a1
    fast_only=update(weight=0.)
    # Relative extrapolation of the variation of the innovation across time.
    changing=rms(u0)/rms(E).clamp_min(2.e-8)
    # Prefer the strong joint constraint for local sources, the current
    # trace for transport once its prior Jacobian has been estimated.
    if j==0:
        blend=(rms(E)/(late+1.e-7)).clamp(0.,1.)
        primary=(1.-blend[...,None])*a2+blend[...,None]*update(w=1.)
    elif j==1:
        blend=(rms(E)/late).clamp(.05,12.)
        gate_n=(.75+.25*blend/(1.+blend))[...,None]
        primary=gate_n*smooth+(1.-gate_n)*a2
    elif j==2:
        blend=(changing/.13).square()
        blend=(blend/(1.+blend)).clamp(.02,.995)
        primary=blend[...,None]*fast+(1.-blend[...,None])*f0
    else:
        blend=(changing/.05).square()
        blend=(blend/(1.+blend)).clamp(.02,.995)
        primary=blend[...,None]*fast+(1.-blend[...,None])*fast_only
    # A held-group diagnostic on the linearized selected path using each measured pair
    # as one indivisible block. It never uses the 16 internal cells.
    candidates=torch.stack((df,du,ds,du4),-1)
    risks=[]
    for group in range(3):
        chosen=torch.arange(33,device=dev)%3==group
        test=torch.cat([i[chosen],v[chosen],torch.arange(9,device=dev)[chosen[:9]]])
        select=torch.ones(75,dtype=torch.bool,device=dev)
        select[test]=False
        X=A[:,:,select]
        g0,b1=normal(X,E[:,:,select])
        dz=[]
        for wt,rs in ((.00001,1.e-13),(1.,1.e-14),(1.,sig[...,None]),(ex(pre),1.e-14)):
            mat=g0+wt*G0[:,None]+torch.diag_embed(ridge[:,None]*.01+rs*reg.square())
            tar=b1+wt*b0[:,None]-(rs*reg.square()*x[:,None,:])[...,None]
            dz.append(torch.linalg.solve(mat,tar)[...,0])
        u=A[:,:,test]@torch.stack(dz,-1)
        risks.append((E[:,:,test,None]-u).square().mean(-2))
    cv=torch.stack(risks).mean(0)
    pc=(-2.*(cv+1.e-23).log()).softmax(-1)
    cvout=(B@(candidates@pc[...,None]))[...,0]
    prior=ex((late/(rms(E)+1.e-8)).square().clamp(.00005,2.))
    likely,_=step(1.,.1,prior,.1*prior,1.e-13)
    move0,_=step(1.,.1,.00001,.001,1.e-14)
    only,_=step(.01,1.,0.,0.,1.e-14)
    stop,_=step(1.,.1,.1,.1,1.e-12)
    low,_=step(1.,0.,.002,.01,1.e-15,1.e-7)
    # The fixed raw initial solver is an intentionally weak matched reader.
    early=e.forward(naive,j,tuple(range(9,19)),32,(1,2,8,1)[j],slice(388,None))
    naive0=gather(ctr(early[:,2:,75:]-early[:,1:-1,75:]),k)
    inc=dx[...,0]
    shift=e.constrain((x[:,None]+inc).flatten(0,1),j)
    next0=state(shift,j,size,steps)[2].unflatten(0,(len(x),n))
    nonlinear=next0[torch.arange(len(x),device=dev)[:,None],torch.arange(n,device=dev),k]
    def rolled(update):
        proposal=e.constrain((x[:,None]+update).flatten(0,1),j)
        new=state(proposal,j,size,steps)[2].unflatten(0,(len(x),n))
        return new[torch.arange(len(x),device=dev)[:,None],torch.arange(n,device=dev),k]
    alt0=rolled(du)
    alt1=rolled(du4)
    views=[y0,alt,y0+restrict(update(weight=0.)),y0+restrict(update(w=1.)),
           y0+restrict(update(diagonal=True)),y0+restrict(update(w=0.)),y0+restrict(nonlinear-y0),
           y0+.5*move,y0*0.,y0-move,wrong,-alt,y0+restrict(update(block="state")),
           y0+restrict(update(block="law")),y0+restrict(update(w=0.,weight=.1)),naive0,y0+add,
           *[y0+restrict(a)for a in (f0,a1,a2,a3,a4,a5,alt0-y0,alt1-y0,a6,a7,a8)],
           *[y0+restrict(a)for a in (primary,cvout,likely,move0,only,stop,
                                      .5*(cvout+primary),.5*(smooth+fast),.5*(fast+f0),low)]]
    base=torch.zeros_like(k,dtype=D)
    exp=lambda u:base+u[:,None]
    second=loss.sort(-1).values[...,1]
    line=[base+j,exp(held),selected(e0),selected(e1),selected(e2),base+k+11,exp(fit),exp(x[:,48]),
          exp(x[:,49]if j else x[:,48]*0.),rms(y0),denom,exp(x[:,50]if j==3 else x[:,48]*0.),
          exp(x[:,51]if j==3 else x[:,48]*0.),exp(rms(x[:,:48])),rms(q),second,
          rms(move)/rms(y0).clamp_min(EPS),after,risk,cond,rms(inc),second-selected(loss)]
    out=ctr(torch.stack(views,2))
    info=torch.stack(line,-1)
    assert out.isfinite().all()and info.isfinite().all()
    return out,info


@torch.no_grad()
def solve(h,q,full=True):
    win,raw,fit,init,data,first=e.initialize(h)
    out=torch.zeros(len(h),q.size(1),len(VIEW),16,device=h.device,dtype=D)
    diagnostics=out.new_zeros(len(h),q.size(1),len(INFO))
    for j in range(4):
        ids=(win==j).nonzero().flatten()
        for idx in ids.split(5 if j==2 else 16):
            if not len(idx):continue
            x,naive,size,steps=infer(h[idx],q[idx],j,raw[j][idx],init[idx],data[idx],first[idx],full)
            out[idx],diagnostics[idx]=item(x,naive,j,data[idx],q[idx],fit[idx,j],size,steps)
    return out,diagnostics
