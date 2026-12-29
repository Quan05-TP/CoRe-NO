"""Unlabeled local dynamics selection, with a paired target-space acquisition.

The operator fits the last exterior increment on the D4 array. Earlier
differences help test the extension and identify the admissible subspace.
Measurements stay in nominal space/time coordinates. No sample ID or
knowledge of this test archive belongs in this module.
"""
import math
import numpy as np
import torch
from scipy.special import j0
from reach53.aperture import design, CORE, GAPS
from .innovation import index
from .passage import difference

# Competing analytic continuations in mesh units. The shell covariance is
# the average over propagation directions. Derivative, broad-band and
# nonsmooth families serve as explicit mismatch alternatives.
RADII = np.geomspace(.004, .79, 29)
LENGTH = np.geomspace(.78,112.,16)
SPEC = (tuple(("Shell",k,0.) for k in RADII)
       +tuple(("Gaussian",1./l,0.) for l in LENGTH)
       +tuple(("Matern",1./l,0.) for l in LENGTH)
       +tuple(("Shift",1./l,q*np.pi/4) for l in (3.,10.,32.) for q in range(4)))
VARIATION = (1.e-8, .0036)
MODES = tuple((name,k,a,e) for e in VARIATION for name,k,a in SPEC)
FAMILIES = ("Shell","Gaussian","Matern","Shift")
STEPS = 4
PRIMARY = "WaveSet"
READERS = (PRIMARY,"Continuation","SparseOnly","NoCarrier","PlaneWave","Unconditional","NoHeldFace","NoPhase","NoTarget","FreeMean",
           "Bare","OnlyShell","OnlySmooth","NoDispersion","HalfStep")
POLICY = "Diameter"
RULES = (POLICY,"Within","MaxVariance","Disagree","LowNoise","Homogeneous")
EXTRAS = ("harmonic","consistency","frequency","deletion","rejected","delta",
          "width","candidates","effect","change","novel","residual","crossing",
          "carrier_weight","carrier_error","carrier_disagreement",
          "bundle_weight","bundle_fit","bundle_disagreement","bundle_order")


def kernels(xy):
    coords = np.vstack((xy,np.array(CORE)+.5))
    delta = coords[:,None]-coords
    r = np.linalg.norm(delta,axis=-1)
    values=[]
    for f,k,a,_ in MODES:
        d = k*r
        if f=="Shell": z=j0(d)
        elif f=="Matern":z=(1.+d)*np.exp(-d)
        elif f=="Shift":
            q=k*(delta@np.array([np.cos(a),np.sin(a)]))
            z=(1.-q*q)*np.exp(-.5*d*d)
        else:z=np.exp(-.5*d*d)
        values.append(z)
    return np.stack(values)


def forms(xy):
    n=len(xy)
    cov=kernels(xy)
    noise=np.array([m[3]for m in MODES])
    q=difference(n)
    t=np.eye(16)-1./16.
    total=cov[:,:n,:n]+noise[:,None,None]*np.eye(n)
    # The unknown common increment is an unrestricted nuisance. Remove it
    # before evaluating the marginal scale and predicting the centered field.
    gram=q@total@q.T
    chol=np.linalg.cholesky(gram)
    wh=np.linalg.solve(chol,np.broadcast_to(q,(len(gram),*q.shape)))
    h=wh.transpose(0,2,1)@wh
    det=2.*np.log(np.diagonal(chol,axis1=1,axis2=2)).sum(1)
    link=cov[:,n:,:n]
    gain=(link@wh.transpose(0,2,1))@wh
    op=t@gain
    # Estimate the common response by universal kriging.
    raw=np.linalg.solve(total,np.ones((len(total),n,1)))[:,:,0]
    raw/=raw.sum(1,keepdims=True)
    full=gain+raw[:,None,:]
    assert np.max(abs(full.sum(-1)-1.))<3.e-6
    cross=t@link@wh.transpose(0,2,1)
    residual=t@cov[:,n:,n:]@t-cross@cross.transpose(0,2,1)
    radius=np.trace(residual,axis1=1,axis2=2)/16.
    prior=np.trace(t@cov[:,n:,n:]@t,axis1=1,axis2=2)/16.
    assert radius.min()>-1.e-11 and np.max(radius-prior)<1.e-10
    # Predict each complete quadrant from the other three. For pilots
    # this omits one pair. All readings in a group are deleted together.
    face=np.argmax(np.stack((-xy[:,0],-xy[:,1],xy[:,0],xy[:,1]),1),1)
    masks=[]
    for j in range(4):
        i=np.where(face==j)[0]
        assert len(i)==n//4
        masks.append(i)
    loo=np.zeros_like(h)
    for take in masks:
        b=h[:,take][:,:,take]
        loo[:,take]=np.linalg.solve(b,h[:,take])
    assert abs(loo.sum(2)).max()<3.e-5
    assert np.isfinite(loo).all()
    return dict(radius=radius.clip(min=0.),prior=prior,read=op,mean=full.mean(1),
                validation=loo,gram=h,logdet=det)



def norm(x):
    return torch.linalg.vector_norm(x,dim=-1)/math.sqrt(x.size(-1))


def center(x):return x-x.mean(-1,True)


def lift(xx):
    """Increment, velocity in quadrature, and offset-free harmonic residual.

    A common nuisance offset is removed across pilot stations. Sum and
    difference of the three consecutive centered values suffice to test
    a local second-order recurrence and estimate its period in ticks.
    """
    old,mid,now = xx.double()[:,:27].reshape(-1,3,9)[:,:,:8].unbind(1)
    u,v,w = map(center,(old,mid,now))
    den = (v*v).sum(1)
    # Estimate the nondimensional frequency using no declared time period.
    a = ((u+w)*v).sum(1)/(2.*den).clamp_min(1.e-80)
    c = a.clamp(-1.,1.)
    mismatch = norm(u+w-2.*c[:,None]*v)/(norm(w-v)+norm(v-u)).clamp_min(1.e-40)
    harmonic = ((.07-mismatch)/.06).clamp(0.,1.)*((1.-c.abs())/.001).clamp(0.,1.)
    harmonic *= (den>1.e-50)
    return c,harmonic,mismatch


class View:
    """Batched evidence from the same geometry on every record in a call."""
    def __init__(self,xy,device):
        self.n = len(xy)
        self.device = device
        self.array = lambda a:torch.as_tensor(a,device=device,dtype=torch.double).contiguous()
        m=forms(xy)
        self.radius,self.prior,self.det=[self.array(m[k]) for k in ("radius","prior","logdet")]
        self.map = self.array(np.concatenate((m["gram"],m["validation"],m["read"],
                                 m["mean"][:,None]),1).reshape(-1,self.n).T)
        self.mask = self.array([[name==k for k in FAMILIES]for name,*_ in MODES])
        self.logprior = -self.mask.sum(0).log()@self.mask.T
        self.shell = self.mask[:,0]
        self.noise = self.array([q[3] for q in MODES])
        self.k = self.array([q[1] for q in MODES])

    def project(self,x):
        v=center(x.double())
        z=(v@self.map).reshape(len(v),len(MODES),-1)
        cv,held,est,dc=z.split((self.n,self.n,16,1),2)
        energy=(cv*v[:,None]).sum(2).clamp_min(1.e-80)
        error=norm(held)/norm(v)[:,None].clamp_min(1.e-40)
        fit=-.5*(self.det+(self.n-1)*energy.log())
        fit=fit-fit.amax(1,True)
        constant=(v.amax(1)==v.amin(1))
        fit[constant]=0.
        return est,dc[:,:,0]+x.mean(1,True),energy,fit,error

    def infer(self,previous,now,params):
        # This sign-invariant temporal comparison is shared by every method
        # using the bank. No hidden change is part of the fit.
        c,coherence,mis=params
        x=now-previous
        pred,dc,energy,fit,hold=self.project(x)
        _,_,_,other,second=self.project(now+previous)
        pair=.5*torch.minimum(coherence,torch.ones_like(coherence))[:,None]
        fit0=.64*fit
        raw=(1.-pair)*fit0+pair*.64*other
        value=(1.-pair)*hold+pair*second
        test=-2.*torch.log(.0004+value.square())
        bias=self.logprior+2.*coherence[:,None]*self.shell
        score=(raw+test+bias)
        variance=energy/(self.n-3)*self.radius
        return dict(pred=pred,dc=dc,scale=energy/(self.n-3),variance=variance,hold=value,
            score=score,uncrossed=raw+bias,
            single=fit0+self.logprior-2.*torch.log(.0004+hold.square()))



def mixture(z,w):
    u=z["pred"]
    mu=(w[:, :, None]*u).sum(1)
    radius=z["variance"]
    between=(w*norm(u-mu[:,None]).square()).sum(1)
    within=(w*radius).sum(1)
    for _ in range(STEPS):
        loss=(radius+norm(u-mu[:,None]).square()).clamp_min(1.e-76).sqrt()
        weight=w/loss
        mu=((weight/weight.sum(-1,True))[:,:,None]*u).sum(1)
    return mu,within,between


def rivals(z,margin):
    return (z-z.amax(1,True)>=-margin)


def consensus(z,w,m,a,omit=False):
    """Lower bound on the absolute gain from a to m, conditional
    on a tolerance ball around every competitive continuation.
    """
    length=norm(m-a)
    dist=norm(z["pred"]-a[:,None])
    cost=norm(z["pred"]-m[:,None])
    radius=z["variance"].clamp_min(0.).sqrt()
    band=rivals(z["score"],3.)
    gap=dist-cost-2.*radius
    optimistic=dist-cost
    lo=gap.masked_fill(~band,torch.inf).amin(1)
    hi=(optimistic*w).sum(1)
    spread=(w*cost).sum(1)
    err=(w*z["hold"]).sum(1)
    agree=(w*((dist>cost).double()+.5*(dist==cost))).sum(1)
    scale=length.clamp_min(1.e-35)
    support=(hi/scale).clamp(0.,1.)
    trust=((.8-err)/.65).clamp(0.,1.).square()
    conflict=spread/scale
    weight=trust*support*((agree-.55)/.4).clamp(0.,1.)/(1.+conflict.square())
    if omit:weight=support
    weight=torch.where(lo>0.,torch.ones_like(weight),weight)
    return weight,lo,err,spread,band.sum(1)


class Continue:
    def __init__(self,g,device,multiple=True):
        from .carrier63 import Carrier
        from .bundle63 import Bundle
        self.multiple=multiple
        self.bundles=[]
        self.g=g
        self.layouts=[]
        self.carriers=[]
        for ix,z in enumerate(design(g)):
            ids,xy=index(z)
            assert np.all(xy[:8]==design(g)[0,:8,:2]+.5)
            self.carriers.append(Carrier(xy,device))
            if multiple:self.bundles.append(Bundle(xy,device))
            self.layouts.append((torch.tensor(ids[:,:len(xy)],dtype=torch.long,device=device),View(xy,device)))
        self.pilot=View(xy[:8],device)
        self.prepare(g,device)

    def prepare(self,g,device):
        # Predict competing hypotheses for the SAME future observation
        # contrast and response. Verify that the marginal pilot is shared.
        blocks=[]
        forecasts=[]
        for j,plan in enumerate(design(g)):
            ids,xy=index(plan)
            n=len(xy)
            cov=kernels(xy)
            reg=cov.copy()
            ix=np.arange(n)
            reg[:,ix,ix]+=np.array([a[-1] for a in MODES])[:,None]
            a=difference(8)
            b=difference(n)[7:]
            x=a@reg[:,:8,:8]@a.T
            q=a.T@np.linalg.inv(x)@a
            if j:np.testing.assert_allclose(x,pilot,rtol=1.e-12,atol=1.e-12)
            pilot=x
            mix=np.zeros((n-8+16,n+16))
            mix[:n-8,:n]=b
            mix[n-8:,n:]=np.eye(16)-1./16.
            body=mix@reg
            loc=body[:,:,:8]@q
            resid=body@mix.T-loc@body[:,:,:8].transpose(0,2,1)
            expected=np.trace(resid[:,-16:,-16:],axis1=1,axis2=2)/16.
            np.testing.assert_allclose(expected,self.pilot.radius.cpu().numpy(),atol=2.e-8)
            blocks.append((self.pilot.array(loc),self.pilot.array(.5*(resid+resid.transpose(0,2,1)))))
            forecasts.append(self.layouts[j][1].radius)
        self.blocks=blocks
        self.genie=torch.stack(forecasts)

    def decide(self,pilot):
        assert pilot.ndim==2 and pilot.size(1)==27
        v=pilot.double()[:,:27].reshape(-1,3,9)[:,:,:8]
        z=self.pilot.infer(v[:,1],v[:,2],lift(pilot))
        weights=z["score"].softmax(1)
        x=center(v[:,2]-v[:,1])
        n=len(x)
        choices=[]
        for j,(loc,resid) in enumerate(self.blocks):
            d=loc.size(1)
            m=(x@loc.view(-1,8).T).view(n,-1,d)
            tmp=m-(weights[:,:,None]*m).sum(1,True)
            between=tmp.transpose(1,2)@(weights[:,:,None]*tmp)
            within=((weights*z["scale"])@resid.flatten(1)).reshape(n,d,d)
            full=within+between
            e=(weights*z["scale"]*self.genie[j]).sum(1)
            def response(r):
                zz=r[:,:-16,:-16]
                yy=r[:,-16:,-16:]
                yz=r[:,-16:,:-16]
                scale=zz.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-78)
                eye=torch.eye(zz.size(1),device=zz.device,dtype=zz.dtype)
                gain=torch.linalg.solve(zz+eye*scale[:,None,None]*2.e-9,yz.transpose(1,2))
                remain=yy-yz@gain
                return (remain.diagonal(dim1=1,dim2=2).mean(1)-remain.mean((1,2))).clamp_min(0.)
            total=response(full)
            inner=response(within)
            trace=lambda a:a[:,:-16,:-16].diagonal(dim1=1,dim2=2).mean(1)
            unknown=(total-e).clamp_min(0.)
            # Unknown common scale cancels from the choice within one row.
            diameter=(total.sqrt()+.65*unknown.sqrt()).square()
            choices.append(torch.stack((diameter,inner,-trace(full),
                -trace(between)/trace(within).clamp_min(1.e-76),e,total),1))
        result=torch.stack(choices,2)
        assert torch.isfinite(result).all()
        return result.argmin(2),result

    def adjust(self,p,base,j):
        assert p.shape==(len(p),75) and base.shape==(len(p),16)
        ids,view=self.layouts[j]
        x=p.double()[:,ids]
        params=lift(p)
        c,harmonic,mismatch=params
        z=view.infer(x[:,0],x[:,1],params)
        a=center(base.double())
        dc=base.double().mean(1,True)
        w=z["score"].softmax(1)
        m,inner,spread=mixture(z,w)
        g,lo,err,radius,size=consensus(z,w,m,a)
        main=a+g[:,None]*(m-a)
        both=(z["dc"]*w).sum(1,True)
        def variant(score,use_gate=True):
            w1=score.softmax(1)
            r,_,_=mixture(z,w1)
            q=dict(z,score=score)
            if use_gate:
                gain=consensus(q,w1,r,a)[0]
                return a+gain[:,None]*(r-a)
            return r
        naked=consensus(z,w,m,a,True)[0]
        signs=norm(m-a).clamp_min(1.e-35)
        threshold=(err<.4).double()
        alpha=.5*torch.ones_like(g)
        carrier,power,err_c,dis_c=self.carriers[j].transfer(x[:,0],x[:,1],params)
        def refine(f):return f+power[:,None]*(carrier-f)
        if self.multiple:
            wave,details=self.bundles[j].transfer(x[:,0],x[:,1],params,power)
        else:
            wave=torch.zeros_like(a)
            details=a.new_zeros((len(a),4))
        def vary(f):
            prior=refine(f)
            return prior+details[:,:1]*(wave-prior)
        choices=(vary(main),refine(main),vary(a),main,refine(a),refine(m),
                 refine(variant(z["uncrossed"])),variant(z["single"]),
                 refine(a+threshold[:,None]*(m-a)),
                 refine(main)+(1.-power[:,None])*g[:,None]*(both-dc),m+both-dc,
                 refine(variant(z["score"].masked_fill(view.shell==0,-torch.inf))),
                 refine(variant(z["score"].masked_fill(view.shell==1,-torch.inf))),
                 refine(a+naked[:,None]*(m-a)),refine(a+alpha[:,None]*(m-a)))
        answers=torch.stack(choices,1)+dc[:,None]
        extra=torch.stack((harmonic,mismatch,c,err,1.-g,signs,radius,size.double(),
             lo,g,inner.sqrt(),spread.sqrt(),w@view.shell,power,err_c,dis_c),1)
        extra=torch.cat((extra,details),1)
        assert answers.size(1)==len(READERS) and extra.size(1)==len(EXTRAS)
        return answers.float(),extra
