"""Exploratory follow-up. Fit phase on two faces, predict the other two.

An operator using only the last increments can interpolate a short wave at
many apparent wavelengths. Require a single wavenumber to transfer between
orthogonal pairs of faces and between instants. The H53 output is retained
unless this exterior check certifies agreement by a fixed numerical rule.
"""
import numpy as np
import torch
from torch import nn
from reach53.aperture import design,GAPS,CORE
from reach53.gradient import Gradient,instruments,trust
from reach53.frontier import centered
from .pencil import observation

RULES=("Guard","NoCross","Harmonic","NoPhase","CrossOnly","Amplitude")
TOL=3.e-3


def modes():
    # Half-circle suffices with independently fitted cosine and sine.
    angle=np.arange(32)*np.pi/32
    freq=np.geomspace(.024,1.35,36)
    basis=np.stack((np.cos(angle),np.sin(angle)),1)
    return (freq[:,None,None]*basis[None]).reshape(-1,2)


def frame(x):
    phase=modes()@x.T
    return np.stack((np.cos(phase),np.sin(phase)),-1)


def idx(z):
    i=np.flatnonzero((z[:,2]==0)&(np.arange(75)!=26))
    j=[np.flatnonzero((z[:,2]==-1)&(z[:,:2]==z[k,:2]).all(1)).item()for k in i]
    x=z[i,:2]+.5
    return i,np.asarray(j),x


def coefficient(x):
    # Global, north/south and east/west fits of one shared spatial frequency.
    full=frame(x)
    assert not (np.abs(x[:,0])==np.abs(x[:,1])).any()
    k,n=full.shape[:2]
    q=np.eye(n)-1./n
    splits=(np.ones(n,bool),abs(x[:,0])>abs(x[:,1]),abs(x[:,0])<abs(x[:,1]))
    matrices=[]
    for mask in splits:
        p=np.eye(n)[mask]
        gram=(p-p.mean(0))@full
        m=gram.transpose(0,2,1)
        regular=TOL*np.eye(2)[None]
        inv=np.linalg.solve(m@gram+regular,m)
        reg=inv@(p-p.mean(0))
        # Coefficients, residual mean, residual sum of squares. A validation
        # face uses the constant fitted on its training complement.
        intercept=p.mean(0)[None,None]-(p.mean(0)[None,None]@full)@reg
        matrices.append(np.concatenate((reg,intercept),axis=1))
    # Compute exterior residual by its sufficient statistics. No giant
    # reconstructions over all stations for every possible Fourier mode.
    aug=np.concatenate((full,np.ones((k,n,1))),2)
    terms=[]
    for mask in splits:
        d=np.eye(n)[mask]
        block=aug[:,mask]
        terms.append((block.transpose(0,2,1)@d,block.transpose(0,2,1)@block))
    maps=np.concatenate([*matrices,*[q[0]for q in terms]],1)
    gram=np.stack([q[1]for q in terms],1)
    return maps.transpose(2,0,1).reshape(n,-1),gram,np.stack(splits).astype("f")


class Cross(nn.Module):
    """One immutable geometry per batched evaluation. No cross-query fitting."""
    def __init__(self,g,a):
        super().__init__()
        z=design(g)[a]
        i,j,x=idx(z)
        maps,gram,mask=coefficient(x)
        plane=np.asarray(CORE)+.5
        h=frame(plane)
        K=len(modes())
        for k,b in (("now",i),("prev",j),("gram",gram),("maps",maps),("mask",mask),
                    ("hidden",h-h.mean(1,keepdims=True)),("omega",modes())):
            dtype=torch.long if k in ("now","prev")else torch.float32
            self.register_buffer(k,torch.as_tensor(b,dtype=dtype).contiguous(),persistent=False)
        self.register_buffer("hh",self.hidden.transpose(1,2)@self.hidden/16.,persistent=False)
        self.dim=K
        self.code=GAPS.index(g)*6+a

    def errors(self,x):
        n=len(x)
        raw=(x@self.maps).reshape(n,self.dim,6,3)
        b=raw[:,:,:3]
        m=raw[:,:,3:]
        # For each validation set, swap the two complementary fits.
        use=torch.stack((b[:,:,0],b[:,:,2],b[:,:,1]),2)
        xx=(x.square()@self.mask.T)[:,None]
        cost=xx-2.*(use*m).sum(3)+((use[...,None,:]@self.gram[None]).squeeze(-2)*use).sum(3)
        scores=(cost/xx[:,:,:1].clamp_min(1.e-10)).clamp(0.,50.)
        return b[:,:,0,:2],scores[:,:,0],scores[:,:,1:].sum(2)

    def forward(self,p):
        before=p.index_select(1,self.prev)
        diff=p.index_select(1,self.now)-before
        d=centered(diff)
        scale=d.square().mean(-1,True).clamp_min(1.e-24).sqrt()
        d=d/scale
        u=centered(before)
        rms=u.square().mean(1,True).clamp_min(1.e-24).sqrt()
        u=u/rms
        coeff,train,held=self.errors(d)
        levels,level_fit,old=self.errors(u)
        # Compare two observations of the same spatial phase with separate
        # complex amplitudes. Neither stage accesses internal measurements.
        score=.18*(train+level_fit)+.32*(held+old)
        energy=(coeff.square().sum(2)*levels.square().sum(2)).sqrt()
        coherence=((coeff*levels).sum(2)/energy.clamp_min(1.e-12)).clamp(-1.,1.)
        def proposal(rate):
            mass=(-3.*len(self.now)*(rate+.021).log()).softmax(1)
            f=(mass[:,:,None]*coeff).flatten(1)@self.hidden.transpose(1,2).reshape(-1,16)
            err=(mass*rate).sum(1,True)
            # The target scatter over spectrally aliased solutions.
            s=torch.einsum("bki,kij,bkj->bk",coeff,self.hh,coeff)
            disagreement=((mass*s).sum(1,True)-f.square().mean(1,True)).clamp_min(0.).sqrt()
            return centered(f)*scale,err,disagreement*scale,mass
        field,risk,spread,mass=proposal(score)
        naive,fit,_,_=proposal(.5*(train+level_fit))
        alignment=(coherence*mass).sum(1,True)
        return field,naive,risk,fit,spread,scale,alignment,mass

def amplitude(x):
    return x.square().mean(-1,True).sqrt()


def trust_phase(risk,spread,field,scale):
    # The spread term prices different hidden outcomes. Agreement only at
    # observed sites is insufficient. All constants predate new-archive use.
    margin=((.20-risk)/.155).clamp(0.,1.)
    scatter=spread/(amplitude(field)+.015*scale).clamp_min(1.e-16)
    return margin*((.8-scatter)/.65).clamp(0.,1.)


@torch.no_grad()
def solve(base,op,p):
    assert (p[:,75].long()==op.code).all()
    dc,init,anchor,scale,unit,*_=base.path(p)
    plane,*metrics=instruments(p,base.banks)
    smooth,curve,speed,change=metrics
    field,naive,risk,fit,spread,size,alignment,mass=op(p)
    w=trust_phase(risk,spread,field,size)
    # Retain the exact reproduced linear limit and protect a smooth
    # exterior from a single-period alias. No label-dependent threshold.
    linear=(curve/.28).clamp(0.,1.)*((smooth-.02)/.32).clamp(0.,1.)
    mix=w*linear
    simple=((.20-fit)/.155).clamp(0.,1.)*linear
    raw=anchor+mix*(field-anchor)
    alt=anchor+simple*(naive-anchor)
    parallel=(anchor*field).mean(1,True)/anchor.square().mean(1,True).clamp_min(1.e-26)
    adjusted=anchor*(1.+mix*(parallel.clamp(0.,2.)-1.))
    choices=torch.stack([raw,alt,field,anchor,mix*field,adjusted],1)+dc[:,None]
    info=torch.cat([mix,simple,risk,fit,spread/size,alignment,
                    mass.square().sum(1,True),linear],1)
    return choices,info


def checks(device="cpu"):
    from reach53.budget import configure
    configure()
    torch.manual_seed(1414)
    base=Gradient("Gradient").to(device).eval()
    for g in GAPS:
        for i,plan in enumerate(design(g)):
            op=Cross(g,i).to(device)
            rng=np.random.default_rng(17481+op.code)
            code=rng.integers(16*32,len(modes()),64)
            k=modes()[code]
            omega=rng.uniform(.12,1.1,size=(len(k),1))
            phase=rng.uniform(0.,6.28,size=(len(k),1))
            def eval_at(xy,t):
                return np.cos(k@(xy+.5).T-omega*t+phase)
            y=eval_at(np.asarray(CORE),0)-eval_at(np.asarray(CORE),-1)
            p=np.column_stack([eval_at(plan[:,:2],plan[:,2]),np.full(len(k),op.code),
                               np.ones(len(k))])
            x=torch.tensor(p,device=device,dtype=torch.float32)
            y=centered(torch.tensor(y,device=device,dtype=torch.float32))
            # A genuine same-frequency rank-two time evolution.
            out,info=solve(base,op,x)
            q=x.clone()
            q[:,:75]*=-2.
            signed=solve(base,op,q)[0]
            assert torch.allclose(signed,-2.*out,rtol=.0005,atol=.00005)
            assert torch.isfinite(out).all()and torch.isfinite(info).all()
            h=centered(out[:,2])
            rel=amplitude(h-y).sum()/amplitude(y).sum()
            rate=info[:,0].mean()
            assert rel<.14,(g,i,float(rel))
            # On random incoherent measurements a validation risk near 1
            # should forbid inheriting a falsely precise candidate.
            q[:,:75]=torch.randn_like(q[:,:75])
            incoherent=solve(base,op,q)[1][:,0]
            assert incoherent.mean()<.12,(g,i,incoherent.mean().item())
            print("phase",g,i,float(rel),float(rate),float(incoherent.mean()),flush=True)
    print("crossfit pass",flush=True)


if __name__=="__main__":checks()
