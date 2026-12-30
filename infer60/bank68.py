"""Batched historical response learners with a nested, pilot-only design.

One support set per independent isolation problem. No shared normalization
or parameter updates across support sets or query windows. All matrix
solves use double precision. Four-window extension of the verified H67 bank.
"""
import torch
from torch.nn.functional import one_hot
from .history67 import KERNEL,LAM,CANDIDATES,indices,N,Y
from .grid68 import PROXIES as H

ANCHORS=("ScoreField","MeanShell","CrossFace","Gradient","AKR","Trace","Recenter","Interleave","NoCalibration",
         "OneSweep","MaskedFNO","Senseiver","DeepONet","SHRED")
PRIMARY="Guarded"
VARIABLE=("Average","TimeStack","BothBest","TimeBest","SoftCV","DirectOnly",
          "ResidualOnly","NoRegularizer","NoHistory","NoPairing","NoTemporal","NoLocation")
BENCH=("CVRidge","CVKernel","CVAll","RobustCV","Stack","UniformBank","MeanHistory")
OTHERS=tuple("Guard"+k for k in ANCHORS[1:])
METHODS=(PRIMARY,)+VARIABLE+BENCH+CANDIDATES+OTHERS
SELECTOR="Benefit"
DECISIONS=(SELECTOR,"HistoryFixed","Nearby","SideMean","AnchorLocal","AnchorFixed",
           "ProxyRidge","ProxyNearest","RiskAverse","TieStable","Shuffled")
assert len(set(METHODS))==len(METHODS)
WIDTH=2+2*N
TINY=1.e-28


def size(x):return x.square().mean(-1).clamp_min(0.).sqrt()


def center(x):return x-x.mean(-1,True)


def features(x,plan):
    now,prev=indices(plan)
    d=x[...,now.tolist()]-x[...,prev.tolist()]
    b=center(x-x[...,:1])
    q=x[...,:27].reshape(*x.shape[:-1],3,9)
    curvature=q[...,2,:]-2.*q[...,1,:]+q[...,0,:]
    unit=(size(d).square()+size(curvature).square()+.0009*size(b).square()).sqrt()
    unit=torch.where(unit>TINY,unit,torch.ones_like(unit))[...,None]
    def vec(z):
        u=z/unit
        return u/(u.square().sum(-1,True)+1.e-24).sqrt()
    a=vec(torch.cat((center(d),.25*d),-1))
    b=vec(b)
    c=vec(torch.cat((center(curvature),.1*curvature),-1))
    return unit,(a,b,torch.cat((a,b,c),-1)/3.**.5)


def similarities(x,z):
    a,b,h=x
    at,bt,ht=z
    da=a@at.transpose(-1,-2)
    db=b@bt.transpose(-1,-2)
    dh=h@ht.transpose(-1,-2)
    r2=(h.square().sum(-1,True)+ht.square().sum(-1).unsqueeze(-2)-2.*dh).clamp_min(0.)
    r=(3.*r2).sqrt()
    return torch.stack((da,db,dh,(-2.*r2).exp(),(1.+r)*(-r).exp(),da*(.3+.7*db.square())),1)


def rowmask(n,fold,device):
    assert n in (16,32)
    i=torch.arange(n,device=device)
    if fold=="Time":return i.reshape(4,-1)
    if fold=="Side":
        assert n==32
        return i.reshape(4,2,-1).transpose(0,1).reshape(2,16)
    raise ValueError(fold)


def analog(sim):
    top,idx=torch.sort(sim,dim=-1,descending=True,stable=True)
    return torch.zeros_like(sim).scatter(-1,idx[...,:5],(7.*top[...,:5]).softmax(-1))


def truncate(cov,cross):
    # CPU and CUDA may choose different bases inside repeated eigenspaces.
    a,b=torch.linalg.eigh(cov)
    a,b=a[...,-8:],b[...,:,-8:]
    limit=(.001*a[...,-1:]).clamp_min(1.e-9)
    fac=torch.where(a>limit,a.clamp_min(1.e-9).reciprocal(),0.)
    return ((cross@b)*fac.unsqueeze(-2))@b.transpose(-1,-2)


class Bank:
    def __init__(self,x,plan,cv=True,geometry=True):
        assert x.ndim==3 and x.size(2)==75 and x.dtype==torch.double
        self.x=x
        self.plan=plan
        b,n,_=x.shape
        self.scale,self.feat=features(x,plan)
        self.gram=similarities(self.feat,self.feat)
        k=self.gram.repeat_interleave(len(LAM),1)
        penalty=x.new_tensor(LAM).repeat(len(KERNEL))
        self.inv=torch.linalg.inv(k+penalty[:,None,None]*torch.eye(n,device=x.device,dtype=x.dtype))
        self.cv={}
        if cv:
            for name in (("Time","Side") if geometry else ("Time",)):
                self.cv[name]=self.fold(name)

    def fold(self,name):
        b,n,_=self.x.shape
        i=torch.arange(n,device=self.x.device)
        f=rowmask(n,name,i.device)
        m=f.shape[1]
        if name=="Time":
            off=torch.arange(n-m,device=i.device)[None]
            keep=off+(off>=f[:,:1])*m
        else:keep=f.flip(0)
        # Solve a block PRESS system using only exterior proxy rows.
        p=self.inv[:,:,f,:]
        held=p.gather(-1,f[None,None,:,None,:].expand(b,N-2,len(f),m,m))
        rest=p.gather(-1,keep[None,None,:,None,:].expand(b,N-2,len(f),m,n-m))
        w=-torch.linalg.solve(held,rest)
        nearest=analog(self.gram[:,3][:,f[:,:,None],keep[:,None,:]])
        basis=truncate(self.gram[:,2][:,keep[:,:,None],keep[:,None,:]],
                       self.gram[:,2][:,f[:,:,None],keep[:,None,:]])
        allw=torch.cat((w,nearest[:,None],basis[:,None]),dim=1)
        out=allw.new_zeros(b,N,len(f),m,n)
        out.scatter_(-1,keep[None,None,:,None,:].expand_as(allw),allw)
        return out.reshape(b,N,n,n).index_select(2,torch.argsort(f.flatten()))

    def query(self,x):
        scale,feat=features(x,self.plan)
        cross=similarities(feat,self.feat)
        raw=cross.repeat_interleave(len(LAM),1)
        kernels=raw@self.inv
        nearest=analog(cross[:,3])
        basis=truncate(self.gram[:,2],cross[:,2])
        w=torch.cat((kernels,nearest[:,None],basis[:,None]),dim=1)
        return w,scale,(kernels*raw).sum(-1).transpose(1,2)

    def use(self,y,q=None):
        z=y/self.scale
        def apply(mat,s):return (mat@z[:,None]).transpose(1,2)*s.unsqueeze(-2)
        cv={k:apply(v,self.scale)for k,v in self.cv.items()}
        return cv,None if q is None else apply(q[0],q[1])


def mix(w,v):return (v*w[:,None,:,None]).sum(2)


def simplex(w):
    a=w.sort(dim=1,descending=True).values
    cand=(a.cumsum(1)-1.)/torch.arange(1,1+w.size(1),device=w.device)
    index=(a>cand).long().sum(1,True).clamp_min(1)-1
    return (w-cand.gather(1,index)).clamp_min(0.)


def optimize(err,domain,init,penalty=.012,steps=32,robust=True):
    b,m,k,r=err.shape
    assert r==Y and domain.shape[1]==m
    d=err.permute(0,2,1,3).contiguous().view(b,k,-1)
    w0=init.expand(b,-1)
    rate=w0.new_ones(b,1)
    def objective(w):
        residual=(w[:,None]@d).view(b,m,r)
        rms=(residual.square().mean(2)+1.e-6).sqrt()
        values=rms@domain.T
        if robust:
            mixture=(values/.065).softmax(-1)
            loss=.065*((values/.065).logsumexp(-1,True)-torch.log(w.new_tensor(float(domain.shape[0]))))
        else:
            mixture=torch.ones_like(values)/len(domain)
            loss=values.mean(1,True)
        scale=(mixture@domain)/rms
        grad=(d@(scale[:,:,None]*residual).reshape(b,-1,1)).squeeze(-1)/r
        delta=w-w0
        return loss+penalty*delta.square().sum(1,True),grad+2.*penalty*delta
    w=w0
    value,grad=objective(w)
    for i in range(steps):
        test=simplex(w-rate*grad)
        val,g=objective(test)
        ok=val<=value+.1*(grad*(test-w)).sum(1,True)
        w,grad,value=[torch.where(ok,a,b)for a,b in ((test,w),(g,grad),(val,value))]
        rate=torch.where(ok,1.2*rate,.5*rate).clamp_max(5.)
    return w,value

def group_weights(truth,mode="Both"):
    n=truth.size(1)
    each=torch.arange(n,device=truth.device)
    if mode=="Both":
        assert n==32
        desc=torch.cat([each*0,1+(each%8>=4).long()])
        a=one_hot(desc,3).T.double()
    elif mode=="Time":a=truth.new_ones(1,n)
    elif mode=="Side":
        assert n==32
        a=one_hot((each%8>=4).long(),2).T.double()
    elif mode=="Inner":
        assert n==16
        a=one_hot((each%4>=2).long(),2).T.double()
        a=torch.cat([torch.ones_like(a[:1]),a],0)
    else:raise ValueError(mode)
    return a/a.sum(1,True)


def weights(held,y,anchor=True,mode="Both",**kw):
    keys={"Both":("Time","Side"),"Time":("Time",),"Side":("Side",),"Inner":("Time",)}[mode]
    scale=size(center(y)).mean(1)
    err=center(torch.cat([held[k]-y[:,:,None]for k in keys],dim=1))
    init=err.new_zeros(1,err.shape[2])
    init[:,int(anchor)]=1.
    v=scale.clamp_min(TINY)[:,None,None,None]
    w,obj=optimize(err/v,group_weights(y,mode),init,**kw)
    empty=scale<TINY
    return torch.where(empty[:,None],init,w),torch.where(empty[:,None],0.,obj)


def join(raw,residual,a):
    h=a[:,:,None]
    return torch.cat((h*0.,h,raw,h+residual),2)


def best(loss):
    return one_hot(loss.argmin(-1),loss.size(-1)).double()


def risk(p,y):return size(center(p-y[:,:,None]))


def forms(bank,q,y,a,b,mode="Both"):
    cv,base=bank.use(y,q)
    err,delta=bank.use(y-a,q)
    held={k:join(cv[k],err[k],a)for k in cv}
    z=join(base,delta,b)
    w,obj=weights(held,y,mode=mode)
    return w,held,z,obj


def evaluate(bank,x,y,a,b,full=True):
    """Transfer fits. a and b are predictions from exactly one frozen anchor."""
    q=bank.query(x)
    w,h,z,obj=forms(bank,q,y,a,b)
    result={PRIMARY:mix(w,z)}
    if not full:return result
    raw=risk(h["Time"],y).mean(1)
    side=risk(h["Side"],y).mean(1)
    scale=size(center(y)).mean(1,True).clamp_min(TINY)
    result.update(Average=mix(weights(h,y,robust=False)[0],z),
          TimeStack=mix(weights(h,y,mode="Time",robust=False)[0],z),
          BothBest=mix(best(raw+side),z),TimeBest=mix(best(raw),z),
          SoftCV=mix((-8.*raw/scale).softmax(1),z),
          NoRegularizer=mix(weights(h,y,penalty=0.)[0],z),
          NoHistory=b,NoLocation=mix(weights(h,y,mode="Time")[0],z),
          NoTemporal=mix(weights(h,y,mode="Side")[0],z))
    # Deliberately scramble the pairing by shifting every time group by
    # two places. Kept out of candidate selection and any risk calibration.
    perm=y.roll(16,1)
    ws,_,zs,_=forms(bank,q,perm,a,b)
    result["NoPairing"]=mix(ws,zs)
    for name,idx in (("DirectOnly",[0,1,*range(2,N+2)]),
                     ("ResidualOnly",[0,1,*range(N+2,2*N+2)])):
        t={k:v[:,:,idx]for k,v in h.items()}
        result[name]=mix(weights(t,y)[0],z[:,:,idx])
    # Standalone history-only regressors do not use anchor features.
    raw=raw[:,2:2+N]
    side=side[:,2:2+N]
    preds=z[:,:,2:2+N]
    base={k:v[:,:,2:2+N]for k,v in h.items()}
    cv={k:torch.cat((v[:,:,:1]*0.,v),2)for k,v in base.items()}
    stack=weights(cv,y,anchor=False,robust=False)[0]
    for name,end in (("CVRidge",9),("CVKernel",N-2),("CVAll",N)):
        result[name]=mix(best(raw[:,:end]),preds[:,:,:end])
    result.update(RobustCV=mix(best(torch.maximum(raw,side)),preds),
           Stack=mix(stack[:,1:],preds),UniformBank=preds.mean(2),
           MeanHistory=y.mean(1,True).expand(-1,len(x[0]),-1))
    for j,name in enumerate(CANDIDATES):result[name]=preds[:,:,j]
    assert set(result)==set(METHODS)-set(OTHERS)
    stats=torch.stack((w[:,0],w[:,1],w[:,2:2+N].sum(1),w[:,2+N:].sum(1),
                       w.square().sum(1),obj[:,0]),1)
    confidence=w[:,None,2:2+N-2]+w[:,None,N+2:N+2+N-2]
    mass=confidence.sum(2)
    align=(q[2]*confidence).sum(2)/mass.clamp_min(TINY)
    report=torch.cat([stats[:,None].expand(-1,x.shape[1],-1),align[:,:,None]],2)
    return result,report


def sketch(p):
    t=p.reshape(*p.shape[:-1],3,9)
    change=t.diff(dim=-2)
    def vec(a):
        z=a.flatten(-2)
        return z/z.square().sum(-1,True).clamp_min(1.e-30).sqrt()
    a=vec(center(t[...,2:3,:]))
    b=vec(change)
    c=vec(center(change.diff(dim=-2)))
    u=size(change.flatten(-2))
    v=size(center(p))
    r=(u/(.02*v+TINY)).log1p()
    return torch.cat([a,b,c,r[...,None]*.4],-1)


def local(p,q):
    """Never compare different query pilots to each other."""
    a,b=map(sketch,(p,q))
    z=a[:,None]-b[:,:,None]
    same=z.square().sum(-1)
    opp=(a[:,None,:,:-1]+b[:,:,None,:-1]).square().sum(-1)+z[...,-1].square()
    distance=torch.minimum(same,opp)
    return .75*(-1.5*distance).softmax(-1)+.25/a.size(1),distance


def split_half(x):
    n=x.shape[0]
    return x.reshape(n,4,2,4,*x.shape[2:]).transpose(1,2).reshape(n*2,16,*x.shape[2:])


def unsplit(x):
    return x.reshape(-1,2,4,4,*x.shape[2:]).transpose(1,2).reshape(-1,32,*x.shape[2:])


def heldout(plan,x,y,anchor):
    """Nested spatial transfer. Fit on one side with time-block selection.

    Every weight, including the final simplex weight, is learned on the
    opposite side. The held-out physical support measurements are not
    shared with the fitting side. Targets here are *exterior* differences.
    """
    a,t,v=map(split_half,(x,y,anchor))
    flip=lambda z:z.reshape(-1,2,*z.shape[1:]).flip(1).reshape_as(z)
    bank=Bank(flip(a),plan,geometry=False)
    q=bank.query(a)
    w,_,allp,_=forms(bank,q,flip(t),flip(v),v,mode="Inner")
    fitted=unsplit(mix(w,allp))
    return size(center(y-fitted)),size(center(y-anchor))


def decide(x,y,anchors,pilot,plans):
    """Only the 27-value query pilot enters this stage. No optional inputs."""
    assert x.shape[1:]==(32,6,75) and y.shape[1:]==(32,16) and pilot.shape[-1]==27
    assert anchors.shape==(*x.shape[:-1],16)
    loss,anchor=[torch.stack(t,2)for t in zip(*[
        heldout(plans[j],x[:,:,j],y,anchors[:,:,j])for j in range(6)])]
    weights,d=local(x[:,:,0,:27],pilot)
    def costs(r):return r-r.mean(-1,True)
    avg=costs(loss)
    cond=weights@avg
    loc=weights@costs(anchor)
    fixed=avg.mean(1,True).expand_as(cond)
    both=split_half(avg).mean(1).view(-1,2,1,6)
    left,right=both.unbind(1)
    scatter=(((weights@avg.square())-cond.square()).clamp_min(0.)*
             weights.square().sum(-1,True)).sqrt()
    # Estimate the scale of spatial shift from two entirely independent
    # calibration directions. Discount gains not replicated across space.
    score=.72*cond+.28*fixed+.15*(left-right).abs()+.2*scatter
    i=d.argmin(2)
    nearest=avg.gather(1,i[:,:,None].expand(-1,-1,6))
    ridge=sketch(x[:,:,0,:27])
    kernel=ridge@ridge.transpose(1,2)
    cross=sketch(pilot)@ridge.transpose(1,2)
    eye=torch.eye(H,dtype=kernel.dtype,device=kernel.device)
    err=cross@torch.linalg.solve(kernel+.3*eye,avg)
    # All scores are costs, and are minimized. Never use the realized
    # purchase. Fixed exposure and randomization are evaluated separately.
    preferences=(score,fixed,cond,torch.maximum(left,right).expand_as(score),loc,
           costs(anchor).mean(1,True).expand_as(score),err,nearest,cond+scatter,
           torch.maximum(cond,fixed),weights@avg.roll(16,1))
    assert len(preferences)==len(DECISIONS)
    choices=torch.stack([v.argmin(-1)for v in preferences],2)
    gain=weights@(size(center(y))[:,:,None]-loss)
    return choices,gain,score
