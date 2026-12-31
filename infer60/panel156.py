"""Repeated-location spectral inference with blocked transfer controls."""
from functools import lru_cache
import torch,numpy as np
from . import layout74 as l,generator81 as gen,cov79 as cv
from .design80 import ctr,rms,dot

NAMES=("Panel","Null","TPS","Raw","Unsteady","Shift","Real","Change","NoPilot","NoExtras","Reverse")
VAR=("Panel","Unsteady","Shift","Real","Change","NoPilot","NoExtras","Reverse")


def thin(s,t):
    def radial(a,b):
        d=((a[:,None]-b[None])**2).sum(-1)
        return .5*d*np.log(np.maximum(d,1.e-300))
    P=np.c_[s,np.ones(len(s))]
    w=np.block([[radial(s,s),P],[P.T,np.zeros((3,3))]])
    u=np.c_[radial(t,s),t,np.ones(len(t))]
    R=np.linalg.solve(w,u.T).T[:,:len(s)]
    np.testing.assert_allclose(R@P,u[:,-3:],atol=1.e-9)
    return R-R.mean(0)


def solver(z):
    return np.linalg.solve(z.T@z+np.eye(z.shape[1])*(.05*len(z)),z.T)


@lru_cache(None)
def geometry(g,device,cut):
    pts=cv.offsets(g)[0].astype(float)+.5
    a,t=pts[:33],pts[81:]
    dist=np.linalg.norm(a[:,None]-a[None],axis=2)+np.eye(33)*1.e10
    step=max(1.,np.median(dist.min(0)))
    theta=np.arange(8)*np.pi/8.
    radius=np.geomspace(np.pi/(2.*np.abs(a).max()),np.pi/step,4)
    k=(radius[:,None,None]*np.stack((np.cos(theta),np.sin(theta)),1)[None]).reshape(-1,2)
    ix=np.r_[0:33,81:97]if cut else np.arange(97)
    w=pts[ix]@k.T
    E=np.c_[np.cos(w),-np.sin(w)]
    G=np.linalg.pinv(pts[ix])
    trend=(a-a.mean(0))@(a-a.mean(0)).T
    idx=np.r_[0:33,0:33,0:9,81:97]
    c=np.repeat([0,1,2,0],[33,33,9,16])
    diff=pts[idx][:,None,:]-pts[idx][None,:,:]
    phi=(diff.reshape(-1,2)@k.T).T
    maps=np.vstack([np.cos(phi),-np.sin(phi)])
    keys=(3*c[:,None]+c[None,:]).ravel()
    back=np.argsort(np.argsort(keys,kind="stable"))
    mask=np.vstack((np.ones((1,4)),1.-np.eye(4)))
    mask=mask/mask.sum(1,keepdims=True)
    arr=lambda x:torch.tensor(np.ascontiguousarray(x),device=device)
    return (arr(solver(E)),arr(E[:9]),arr(G),arr(trend),arr(E),arr(thin(a,t)),arr(ix),arr(mask),
            arr(back),[arr(maps[:,keys==s])for s in range(9)])


def cplx(u):
    x,y=u.chunk(2,-1)
    return torch.complex(x,y)/np.sqrt(2.)


def real(u):return torch.cat((u.real,u.imag),-1)


def prepare(h,g,cut=False):
    R,P,G,trend,E,T,ix,mask,back,maps=geometry(g,h.device,cut)
    m,d=gen.moments(h,g)
    x,_=l.gather(h,g)
    last=x[:,:,0,9:18].double()-x[:,:,0,:9].double()
    m=m-m[:,:,:33].mean(-1,True)
    size=d[:,:,:33].norm(dim=-1).reshape(len(d),4,5).mean(-1)
    size=size.repeat_interleave(5,1)[...,None]+1.e-8
    uv,m,ell=d[:,:,ix]/size,m[:,:,ix]/size,last/size
    mu=m.unflatten(1,(4,5)).mean(2)
    du=(m-mu.repeat_interleave(5,1))*np.sqrt(5./4.)
    avg=mask.repeat_interleave(5,1)/5.
    zd,zm=cplx(uv@R.T),cplx(du@R.T)
    def power(z):return avg@z.abs().square()
    p,q=power(zd),power(zm)
    def nug(a,b):
        v=avg@a.square().mean(-1,True)
        return (v-b.sum(-1,True)).maximum(.01*v).clamp_min(1.e-20)
    nd,nm=nug(uv,p),nug(du,q)
    H=P*p.repeat(1,1,2)[:,:,None]
    M=H@P.T+torch.eye(9,device=h.device)*nd[...,None]
    zl=cplx(ell[:,None]@torch.linalg.solve(M,H))
    def spectra(mid):
        u=torch.stack((zd[:,None].expand_as(zl),mid[:,None].expand_as(zl),zl),-1)
        B=torch.einsum("nfjkc,nfjkd->nfkcd",u*avg[None,:,:,None,None],u.conj())
        B[...,2,2]+=(p-B[...,2,2].real).clamp_min(0.)
        return B
    raw=spectra(zm)
    shift=spectra(zm.unflatten(1,(4,5)).roll(2,2).flatten(1,2))
    steady=(mask@cplx(mu@R.T).abs().square()-.2*q).clamp_min(0.)
    moment=mask@((mu[:,:,:,None]*mu[:,:,None,:]).flatten(2))
    moment=moment.unflatten(-1,(mu.size(2),mu.size(2)))
    fluct=(E*q.repeat(1,1,2)[:,:,None])@E.T
    val,vec=torch.linalg.eigh(moment-.2*fluct)
    slope=.5*((G@vec).square().sum(-2)*val.clamp_min(0.)).sum(-1)
    noise=torch.cat([nd.expand(-1,-1,33),nm.expand(-1,-1,33),nd.expand(-1,-1,9)],2)
    return raw,shift,steady,slope,noise,trend,back,maps


def systems(h,g,variants=VAR):
    fits=prepare(h,g)
    result=[]
    for key in variants:
        raw,shift,steady,slope,noise,trend,back,maps=prepare(h,g,True) if key=="NoExtras"else fits
        B=shift.clone()if key=="Shift"else raw.clone()
        if key=="Real":B=B.real.to(B.dtype)
        if key=="Reverse":B=B.conj().resolve_conj()
        if key=="Change":B=B*torch.eye(3,device=h.device)
        if key=="NoPilot":B=B*B.real.new_tensor([[1.,1.,0.],[1.,1.,0.],[0.,0.,1.]])
        if key!="Unsteady":B[...,1,1]+=steady
        z=real(B.flatten(-2).transpose(-1,-2))
        Q=torch.cat([z[:,:,a]@maps[a] for a in range(9)],-1)
        cov=Q[:,:,back].reshape(len(h),5,91,91)
        if key!="Unsteady":cov[:,:,33:66,33:66]+=slope[...,None,None]*trend
        C=cov[:,:,:75,:75]+torch.diag_embed(noise)
        sd=C.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-28).sqrt()
        Z=C/sd[...,None]/sd[...,None,:]
        L=torch.linalg.cholesky(.5*(Z+Z.transpose(-1,-2))+torch.eye(75,device=h.device)*1.e-10)
        target=cov[:,:,:75,75:]/sd[...,None]
        result.append(ctr(torch.cholesky_solve(target,L)/sd[...,None]))
    return torch.stack(result,2)


def mix(x,y,target,steps=25):
    # Solve the bounded two-dimensional quadratic exactly at each IRLS step.
    x=x.expand_as(y)
    t=target.expand_as(y)
    a,b,c,d,e=dot(x,x),dot(y,y),dot(x,y),dot(x,t),dot(y,t)
    w=torch.ones_like(a)
    for step in range(steps):
        A,B,C,D,E=[(v*w).sum(1)for v in (a,b,c,d,e)]
        # A singular two-feature system has an optimum on the boundary.
        det=A*B-C.square()
        safe=det.clamp_min(1.e-50)
        zero=torch.zeros_like(A)
        one=zero+1.5
        AA=A.clamp_min(1.e-50)
        BB=B.clamp_min(1.e-50)
        r=torch.stack(((D*B-C*E)/safe,zero,one,D/AA,(D-1.5*C)/AA),-1).clamp(0.,1.5)
        s=torch.stack(((E*A-C*D)/safe,E/BB,(E-1.5*C)/BB,zero,one),-1).clamp(0.,1.5)
        score=A[...,None]*r.square()+B[...,None]*s.square()+2*(C[...,None]*r*s-D[...,None]*r-E[...,None]*s)
        k=score.argmin(-1,True)
        alpha=r.gather(-1,k).squeeze(-1)
        beta=s.gather(-1,k).squeeze(-1)
        residual=alpha[:,None,:,None]*x+beta[:,None,:,None]*y-t
        w=1./(residual.norm(dim=-1)+1.e-6)
    return alpha,beta


def inputs(h,q,g):
    old,y=l.gather(h,g)
    v=torch.cat((old[:,:,0],q),1)
    m,d=gen.packet(v,g)
    lag=v[...,9:18].double()-v[...,:9].double()
    x=torch.cat([d,ctr(m),lag],-1)
    return x,ctr(y)


def predict(x,mat):
    train=torch.einsum("nkjr,nkdrs->nkjds",x[:,:20].unflatten(1,(4,5)),mat[:,1:]).flatten(1,2)
    test=torch.einsum("ntr,ndrs->ntds",x[:,20:],mat[:,0])
    return ctr(torch.cat((train,test),1))


def fit(h,q,g):
    mat=systems(h,g)
    x,y=inputs(h,q,g)
    spec=predict(x,mat)
    T=geometry(g,h.device,False)[5]
    tps=ctr(x[...,:33]@T.T)
    aug=torch.cat((spec,torch.zeros_like(spec[:,:,:1])),2)
    a,b=mix(tps[:,:20,None],aug[:,:20],y[:,:,None])
    vals=ctr(aug[:,20:]*b[:,None,:,None]+tps[:,20:,None]*a[:,None,:,None])
    v=torch.cat((vals[:,:,:1],vals[:,:,-1:],tps[:,20:,None],spec[:,20:,:1],vals[:,:,1:-1]),2)
    assert v.shape==(*q.shape[:2],len(NAMES),16) and torch.isfinite(v).all()
    return v,torch.stack([a,b],-1),spec,tps


def run(h,q,g,block=32):
    return tuple(map(torch.cat,zip(*(fit(x,t,g)for x,t in zip(h.split(block),q.split(block))))))
