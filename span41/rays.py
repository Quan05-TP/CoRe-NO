"""Off-grid inverse of a finite-pitch, finite-band wavefront.

A single sample consists of 75 exterior levels. A smooth background
is projected out. Incidence, fractional delay, curvature and amplitude
are profiled at both candidate temporal scales. No case identifier
or signal from another sample is used. The aperture, low-pass response,
nominal delay lattice and candidate clocks are instrument priors.
"""
import math
import torch
from pulse38.families import spacetime
from frontier36 import risk


def geom(device,degree=1):
    q=spacetime(device)
    q[:,:2]*=3.
    a,b,t=q[:75].T
    u=[torch.ones_like(t)]
    if degree>=1:u.extend([a,b,t])
    if degree>=2:u.extend([a*a,b*b,a*b,t*t,a*t,b*t])
    return q,torch.linalg.qr(torch.stack(u,1),mode="reduced").Q.contiguous()


def normalize(z,basis):
    return z-((z@basis)@basis.T)


def screen(t,deriv=False):
    band=.22916666666666666
    v=t.clamp(-12.,12.)*(math.pi/12.)
    w=.5+.5*v.cos()
    z=t*(math.pi*band)
    s=torch.sinc(t*band)
    if not deriv:return w*s
    factor=torch.where(t.abs()>.0002,(z.cos()-s)/t,-(math.pi*band)**2*t/3.)
    return w*s,w*factor-(math.pi/24.)*v.sin()*s


def atom(h,q,grad=False):
    a,b,t=q.T
    u,v,d,r,c=h.unsqueeze(-1).unbind(-2)
    rho=a*a+b*b
    z=rho*r-2.*(a*u+b*v)
    norm=(1.+z*r).clamp_min(1.e-4).sqrt()
    delay=z/(norm+1.)
    f=c*t-d-delay
    if not grad:return screen(f)/norm
    k,s=screen(f,True)
    signal=k/norm
    su=s/norm
    fd=(su+signal*r/norm)/norm
    # delta'= (rho-delta^2)/(2*norm) in inverse range.
    partial=-.5*fd*(rho-delay.square())-signal*delay/norm
    return signal,torch.stack([fd*a,fd*b,-su,partial],-2)


def initialize(device="cuda",n=4096,degree=1,centers=(4.,16.,-8.,-20.),
               speeds=(3.,5.),ridge=.000010):
    q,Q=geom(device,degree)
    vec=torch.quasirandom.SobolEngine(4,seed=4110583,scramble=True).draw(n,dtype=q.dtype).to(device)
    angle=math.tau*vec[:,0]
    proj=(1.-vec[:,1].square()).sqrt()
    radius=(-1.96-5.33*vec[:,3].square()).exp()
    centers=q.new_tensor(centers)
    speeds=q.new_tensor(speeds)
    d,c=torch.meshgrid(centers,speeds,indexing="ij")
    dx=vec[:,2]-.5
    par=torch.stack([proj*angle.cos(),proj*angle.sin(),dx,radius,dx*0.],1)
    add=torch.zeros(len(centers)*len(speeds),1,5,device=device,dtype=q.dtype)
    add[:,0,2]=d.flatten()
    add[:,0,4]=c.flatten()
    bank=add+par
    z=normalize(atom(bank,q[:75]),Q)
    mag=(z.square().sum(-1,True)+ridge).sqrt()
    keys=(z/mag).flatten(0,1).T.contiguous().float()
    return q,Q,bank,keys,ridge


def projected(y,h,q,Q,ridge,grad,signal=atom):
    z=signal(h,q,grad)
    v,t=z if grad else (z,None)
    g=normalize(v,Q)
    proj=(g*y[:,None]).sum(-1)
    a=proj/(g.square().sum(-1)+ridge)
    product=a*proj
    return product,a,t,g


def refine(y,h0,q,Q,ridge,steps=6,signal=atom):
    h=h0
    first=None
    lo=h[...,2:3].round().sub(.51)
    hi=lo+1.02
    unit=q.new_tensor([.068,.068,.26,.007])
    eye=torch.eye(5,dtype=q.dtype,device=q.device)
    for j in range(steps):
        score,a,t,g=projected(y,h,q,Q,ridge,True,signal)
        if first is None:first=score
        dz=normalize(t.flatten(1,2),Q).reshape_as(t)
        jac=torch.cat([dz*(a[...,None,None]*unit[:,None]),g[...,None,:]],-2)
        H=jac@jac.transpose(-2,-1)
        residual=y[:,None]-g*a[...,None]
        b=jac@residual[...,None]
        b[...,4,0]-=ridge*a
        H[...,4,4]+=ridge
        L,info=torch.linalg.cholesky_ex(H+(.026 if j<2 else .001)*eye)
        step=torch.cholesky_solve(b,L).squeeze(-1)[...,:4]
        step=step*(1.65/step.norm(dim=-1,keepdim=True).clamp_min(1.e-9)).clamp_max(1.)
        u=h.clone()
        u[...,:4]+=step*unit
        uv=u[...,:2]
        uv.div_(uv.norm(dim=-1,keepdim=True).clamp_min(1.000001))
        u[...,2:3]=torch.maximum(lo,torch.minimum(hi,u[...,2:3]))
        u[...,3].clamp_(.00043,.15)
        cur=projected(y,u,q,Q,ridge,False,signal)[0]
        h=torch.where(((info==0)&(cur>=score))[...,None],u,h)
    s,a,_,g=projected(y,h,q,Q,ridge,False,signal)
    return h,s,a,s if first is None else first,g


def trace(x,cache,keep=4,steps=6,positive=True):
    q,Q,bank,index,ridge=cache[:5]
    signal=cache[5] if len(cache)>5 else atom
    x=x.double()
    detrend=normalize(x-x[:,:1],Q)
    scale=risk.rms(detrend)
    y=detrend/scale
    similarity=(y.float()@index).unflatten(-1,bank.shape[:2])
    idx=(similarity if positive else similarity.abs()).topk(keep,-1).indices
    i=torch.arange(len(bank),device=x.device)
    start=bank[i[None,:,None],idx].flatten(1,2)
    h,s,a,init,g=refine(y,start,q[:75],Q,ridge,steps,signal)
    v=signal(h,q[75:])
    p=(v[...,:16]-v[...,16:])*a[...,None]
    return p*scale[:,None],h,s/75.,a,init/75.,g,scale


def compute(x,cache,batch=192,**opts):
    records=[]
    for xx in x.split(batch):
        p,h,s,a,init,g,scale=trace(xx,cache,**opts)
        records.append((p,h,s,a,init,scale))
    return tuple(torch.cat(u) for u in zip(*records))


def fitted(x,cache,keep=7,steps=9,positive=True):
    # No metadata enters the projection or restraint. A quadratic
    # trend may obscure tiny pulses. Use presence of temporal energy
    # as a separate diagnostic, not as part of the shape optimizer.
    q,Q,bank,index,ridge=cache[:5]
    p,h,s,a,init,g,scale=trace(x,cache,keep,steps,positive)
    eg=(a>0) if positive else (s>0)
    score=s*eg
    maximum,j=score.max(1,True)
    def take(z):return z[torch.arange(len(z),device=z.device),j[:,0]]
    # Effective leverage of the hidden section relative to what was observed.
    n=scale[:,None]
    relative=risk.rms(p)/n
    signal=relative.squeeze(2)
    # Posterior over separated local maxima. In a poorly exposed
    # continuation, even a tiny difference of fits can change the forecast.
    weights=(-1.68*(1.001-score).clamp_min(.001).log()).softmax(1)
    strength=take(signal)[:,None]
    weak=(24./strength.clamp_min(.01)).clamp_max(1.)
    peak=take(p)
    gain=(1./(1.+.00034*signal.square()))[...,None]
    avg=(weights[...,None]*p*gain).sum(1)
    delta=risk.rms(p-peak[:,None]).squeeze(2)/scale
    variation=(weights*delta.clamp_max(10.).square()).sum(1,True).sqrt()
    # Reject distant side lobes. For an unresolved sparse front
    # retain the right to return the exact zero action.
    loose=(maximum>.955).to(x)
    accepted=(maximum>.978)&(strength<72.)
    hard=peak*accepted
    mix=(.75*peak*weak.sqrt()+.25*avg)*loose
    both=(maximum-.91).div(.08).clamp(0.,1.)/(1.+.12*variation)
    soft=both*(.78*avg+.22*peak*weak)
    state=take(h)
    ranks=score.unflatten(-1,(len(bank),keep)).amax(2)
    ambiguity=maximum-ranks.topk(2,-1).values[:,1:]
    k=risk.geometry(x.device)
    tau=risk.scale(x.double(),k)
    mag=risk.rms(x.double()-x.double().mean(1,True))
    amount=take(a)[:,None].abs()
    level=scale/mag
    stat=torch.cat((maximum,ambiguity,init.amax(1,True),strength,variation,
                    risk.rms(avg)/scale,amount,level,tau/mag,state,accepted.double()),1)
    return hard,soft,mix,stat


@torch.no_grad()
def predict(x,n=16384,degree=2,keep=7,steps=9,batch=128,**kw):
    cache=initialize(x.device,n,degree,**kw)
    results=[fitted(v,cache,keep=keep,steps=steps)for v in x.split(batch)]
    ans=tuple(torch.cat(z)for z in zip(*results))
    assert all(torch.isfinite(z).all()for z in ans)
    return ans
