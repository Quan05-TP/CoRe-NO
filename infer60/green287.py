"""H287. Variable projection for damped responses under boundary uncertainty.

The one-dimensional state basis diagonalizes a discrete spatial generator.
For inactive boundary rows, distinguish a fixed-zero edge from a stationary
edge trace with unknown value. Orthogonality is not assumed. This solver
fits ten dense exterior times and predicts both query clocks independently.
"""
from functools import lru_cache
import torch,numpy as np
from . import phase260 as ph
from .design80 import rms,ctr
D=torch.double
EDGES=("trace","fixed","wrap","mirror")
MODES=((12,.008),(18,.0035),(24,.002))
NAMES=("Profile","Independent","Raw","Selected","Admit","Intermediate","Mean","Confidence",
       *EDGES,"Coarse","Medium","Fine","NoLate","Exact","Constant","Uniform","NoDamping")
FIELDS=("cost","rate","decay","edge","k","age","clockgap","level","change","early","history",
        "velocity","error","shrink","update","amplitude","rank","press")
EPS=1.e-13


def axis(kind):
    n=64
    x=np.arange(n)
    d=abs(x[None]-x[:,None])
    def operator(d):
        return np.select([d==0,d==1,d==2],[2.5,-4/3,1/12],0.)
    A=operator(d)
    if kind in ("trace","fixed"):
        inside=np.arange(2,n-2)
        boundary=np.array([0,1,n-2,n-1])
        M=A[2:-2,2:-2]
        vals,vec=np.linalg.eigh(M)
        V=np.zeros((n,n))
        V[inside,4:]=vec
        V[boundary,:4]=np.eye(4)
        if kind=="trace":
            V[inside,:4]=-np.linalg.solve(M,A[2:-2,boundary])
            # Two of the four edge vectors are almost parallel for low
            # frequencies. Orthogonalize only inside the zero eigenspace.
            V[:,:4]=np.linalg.qr(V[:,:4],mode="reduced")[0]
        vals=np.r_[np.zeros(4),vals]
        A[boundary]=0.
        if kind=="fixed":A[:,boundary]=0.
    else:
        if kind=="wrap":A=operator(np.minimum(d,n-d))
        else:
            assert kind=="mirror"
            A=A+operator(x[:,None]+x[None]+1)+operator(2*n-1-x[:,None]-x[None])
        vals,V=np.linalg.eigh(A)
    W=np.linalg.inv(V)
    assert np.abs(A@V-V*vals[None]).max()<2.e-11
    return np.maximum(0.,vals),V,W


@lru_cache(None)
def coords(device):
    a,z,idx,inv,_=ph.layout.layout(64)
    xy=z[z[:,2]==1,:2]+32
    ids=np.stack([idx[z[:,2]==t]for t in range(1,11)])
    lo,hi=ph.w.details(device,64)[1:3]
    late=ph.layout.short.l.array(14)[0]
    def pt(u):return torch.as_tensor(u,device=device,dtype=torch.long)
    return pt(ids),lo,hi,pt(xy),pt(late[:,:2]+32),pt(np.array(ph.layout.short.l.CORE)+32),pt(late[:,2])


@lru_cache(None)
def layout(device,kind,k):
    v,V,W=axis(kind)
    xi,yi=np.where((v[:,None]+v[None])<=(k*np.pi/64)**2)
    if kind=="fixed":
        keep=(xi>=4)&(yi>=4)
        xi,yi=xi[keep],yi[keep]
    target=lambda z:torch.as_tensor(z,device=device,dtype=D)
    l=target(v[xi]+v[yi])
    E=target(V)
    def basis(s):
        x,y=s.T
        return E[:,xi][x]*E[:,yi][y]
    ids,lo,hi,xy,late,core,clock=coords(device)
    X,B,C=[basis(s)for s in (xy,late,core)]
    # Scale columns to compensate for the limited aperture.
    norm=X.square().sum(0).clamp_min(.001).sqrt()
    X=X/norm
    ident=torch.eye(len(l),device=device,dtype=D)
    P=torch.linalg.solve(X.T@X+.002*ident,X.T)
    return X,B/norm,C/norm,l,P


def temporal(c,g,l,t):
    c,g=c[:,None,None],g[:,None,None]
    t=t[...,None]
    arg=c.square()*l-g.square()
    w=arg.abs().clamp_min(1.e-16).sqrt()
    a=t*w
    decay=(-t*g).exp()
    co=torch.where(arg>=0.,a.cos(),a.clamp(-20.,20.).cosh())
    si=torch.where(arg>=0.,a.sin(),a.clamp(-20.,20.).sinh())/w
    value=decay*(co+g*si)
    # d/d(arg) of cos(wt)+g*sin(wt)/w with analytic continuation at 0.
    use=torch.where(arg.abs()>1.e-8,arg,torch.ones_like(arg))
    slope=torch.where(arg.abs()>1.e-8,(t*co-si)/use,-t.pow(3)/3.)
    z=.5*decay*(-t*si+g*slope)
    dc=2.*l*c*z
    dg=-t*value+decay*si-2.*g*z
    return value,dc,dg


def profile(h,kind,k,pen):
    X,B,C,l,P=layout(h.device,kind,k)
    t=torch.arange(1.,11.,device=h.device,dtype=D)
    cost=(pen*(l*(64./np.pi)**2)).exp()*.00012
    gram=X.T@X
    rhs=h@X
    N=len(h)
    def solve(x):
        T,C0,G=temporal(x[:,0],x[:,1],l,t)
        L=torch.linalg.cholesky(gram*(T.mT@T)+torch.diag(cost))
        a=torch.cholesky_solve((rhs*T).sum(1)[:,:,None],L).squeeze(2)
        diff=h-(a[:,None]*T)@X.T
        value=diff.square().sum((1,2))+(cost*a.square()).sum(1)
        return value,a,L,diff,T,C0,G
    v=h@P.T
    mid=v[:,1:-1]
    den=mid.square().sum(1)
    num=(mid*(2.*mid-v[:,2:]-v[:,:-2])).sum(1)
    rates=torch.linspace(.35,7.8,48,device=h.device,dtype=D)
    trials=2.*(1.-(rates[:,None]*l.sqrt()).cos())
    cost0=((num[:,None]-trials[None]*den[:,None]).square()/(.08*den.mean(1,True)+den+EPS)[:,None]).sum(-1)
    base=rates[cost0.argmin(1)]
    best=h.new_full((N,),1.e16)
    keep=h.new_zeros((N,2))
    def consider(x,v):
        nonlocal best,keep
        keep=torch.where((v<best)[:,None],x,keep)
        best=torch.minimum(best,v)
    starts=[base,base*.83,base*1.18,*[base*0.+r for r in (.9,1.7,2.5,3.35,4.2,5.05,5.8,6.5)]]
    for c in starts:
        x=torch.stack((c,base*0.+.006),1)
        consider(x,solve(x)[0])
    x=keep
    eye=torch.eye(2,device=h.device,dtype=D)
    for it in range(9):
        v,a,L,r,T,dc,dg=solve(x)
        consider(x,v)
        deriv=(torch.stack((dc,dg),1)*a[:,None,None])@X.T
        J=deriv.flatten(2)
        K=(T[:,None]*(deriv@X)).sum(2).transpose(1,2)
        S=J@J.mT-K.mT@torch.cholesky_solve(K.contiguous(),L)
        dw=torch.linalg.solve(S+eye*.0001,J@r.flatten(1).unsqueeze(2)).squeeze(2)
        delta=(x+dw.clamp(-.35,.35))
        x=torch.stack((delta[:,0].clamp(.05,9.),delta[:,1].clamp(0.,.12)),1)
    consider(x,solve(x)[0])
    v,a,L,r,T,dc,dg=solve(keep)
    return keep,a,L,r


def response(h,q,kind,k,pen):
    ids,lo,hi,xy,late,core,clock=coords(h.device)
    X,B,C,l,P=layout(h.device,kind,k)
    tm=torch.arange(12.,19.,device=h.device,dtype=D)
    early=h[:,ids].double()
    scale=rms(early.flatten(1)).clamp_min(1.e-9)
    U=early/scale[:,None,None]
    theta,a,L,r=profile(U,kind,k,pen)
    rate,loss=theta.unbind(1)
    obs=q.double()/scale[:,None,None]
    amp=rms(U.diff(dim=1).flatten(1)).clamp_min(.000001)
    error=rms(r.flatten(1))
    relative=rms(r.diff(dim=1).flatten(1))/amp
    Z=obs[...,hi]-obs[...,lo]
    size=ph.w.fault(Z).clamp_min(.00001)
    def basis(Q,t,g):
        y=temporal(rate,g,l,t.flatten())[0].unflatten(1,t.shape)
        return Q*y
    grid=tm[:,None]+clock[None]
    O=basis(B,grid,loss)
    Y=basis(C,tm[:,None],loss)-basis(C,tm[:,None]-1.,loss)
    H=(O@a[:,None,:,None])[...,0]
    residual=obs[:,:,None]-H[:,None]
    delta=residual[:,:,:,hi]-residual[:,:,:,lo]
    e=rms(residual)/(rms(obs).clamp_min(.00001))[:,:,None]
    ed=rms(delta)/size[:,:,None]
    pri=obs[...,lo[:9]]-obs[...,:9]
    past=rms(residual[:,:,:,lo[:9]]-residual[:,:,:,:9])/ph.w.fault(pri)[:,:,None].clamp_min(.00001)
    score=.45*e+.45*ed+.10*past
    age=score.argmin(2)
    i=torch.arange(len(h),device=h.device)[:,None]
    j=torch.arange(q.size(1),device=h.device)[None]
    take=lambda x:x[i,j,age]
    R=Y[i,age]
    S=O[i,age]
    z=take(residual)
    pred=(R@a[:,None,:,None])[...,0]
    back=torch.cholesky_solve(S.mT.contiguous(),L[:,None])
    kernel=S@back
    cross=R@back
    eye=torch.eye(75,device=h.device,dtype=D)
    def update(w):
        return pred+(cross@torch.linalg.solve(kernel+w*eye,z[...,None])).squeeze(-1)
    weak=update(1.)
    exact=update(.001)
    joint=update(.05)
    nodamp=basis(C,tm[:,None],loss*0.)-basis(C,tm[:,None]-1.,loss*0.)
    no=(nodamp[i,age]@a[:,None,:,None])[...,0]
    extend=lambda x:x[:,None].expand_as(size)
    d=score.sort(2).values
    gap=d[...,1]-d[...,0]
    loss0=.5*extend(error+relative)+take(score)
    conf=(1.+(loss0/.4).pow(2)).reciprocal()
    values=torch.stack((weak,pred,joint,exact,no),2)
    magnitude=rms(ctr(weak))/size
    diagnostics=torch.stack([loss0,extend(rate),extend(loss),0.*size+EDGES.index(kind),0.*size+k,age+12.,
        gap,take(e),take(ed),take(past),extend(error),extend(relative),extend(amp),conf,
        rms(weak-pred)/size,magnitude,0.*size+len(l),rms(joint-exact)/size],2)
    return ctr(values)*scale[:,None,None,None],diagnostics


def process(h,q):
    cases=[response(h,q,edge,k,pen)for edge in EDGES for k,pen in MODES]
    Z,v=[torch.stack(z,2)for z in zip(*cases)]
    price=v[...,0]
    i=torch.arange(len(h),device=h.device)[:,None]
    j=torch.arange(q.size(1),device=h.device)[None]
    best=price.argmin(2)
    info=v[i,j,best]
    a,u,c,e,n=Z[i,j,best].unbind(2)
    simple=(v[...,10]+v[...,11]).argmin(2)
    hist=Z[i,j,simple,0]
    history=Z[i,j,simple,1]
    log=-(price+.0002).log()*5.
    avg=(log.softmax(2)[...,None]*Z[:,:,:,0]).sum(2)
    block=lambda sl:Z[:,:,sl,0][i,j,price[:,:,sl].argmin(2)]
    edge=[block(slice(3*s,3*s+3))for s in range(len(EDGES))]
    band=[block(slice(s,None,3))for s in range(len(MODES))]
    gate=info[:,:,13:14]
    factor=(2.5/info[...,15:16].clamp_min(.0001)).clamp_max(1.)
    shrink=gate*factor
    values=torch.stack([a*shrink,hist,u,a,gate*a,c,avg,avg*shrink,*edge,*band,history,e,
                         .5*(u+a),Z[:,:,:,0].mean(2),n],2)
    assert values.size(2)==len(NAMES)and info.size(2)==len(FIELDS)
    return values,info


def solve(h,q):
    def fixed(x,y):
        num=len(x)
        ids=torch.arange(12,device=x.device).clamp_max(num-1)
        return tuple(v[:num]for v in process(x[ids],y[ids]))
    return tuple(torch.cat(v)for v in zip(*[fixed(x,y)for x,y in zip(h.split(12),q.split(12))]))
