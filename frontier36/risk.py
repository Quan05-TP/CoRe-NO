"""Conditional risk on directional actions under uncertain source laws.

Fit a soft retrieval metric on exterior increments. Find nearby
source *cases*, then compare actions in the local coordinates of
each source. A high posterior probability on a propagation mode is
not enough. Decide using estimated improvement in true RMS distance.

A shift test asks if a bounded amount of unexplained probability
mass could reverse the gain. The distributional statement is about a
local scalar utility on sources, not a coverage theorem for an
unfamiliar target system.
"""
import math
import torch
from inverse29.generators import grid

MODE="Thermal1Now"


def rms(d,eps=1.e-24):
    return d.square().mean(-1,keepdim=True).clamp_min(eps*eps).sqrt()


def unit(d):
    return d/rms(d)


def corr(a,b):
    return (unit(a)*unit(b)).mean(-1,True).clamp(-1.,1.)


def geometry(device):
    g=grid(MODE)
    p={tuple(row):i for i,row in enumerate(g[:75])}
    flank=[p[x,y,t]for t in range(-3,1)for s in (-1,1)
           for y in (5.5*s,6.5*s)for x in (-1.5,-.5,.5,1.5)]
    pole=[p[x,y,t]for t in (-1,0)for x in (-5.5,5.5)for y in (-.5,.5)]
    allpairs=[(p[x,y,t],p[x,y,t-1])for x,y,t in p if (x,y,t-1)in p]
    core=[i for i,(x,y,t)in enumerate(g[75:235])if t==2 and abs(y)<2]
    assert len(core)==16 and len(allpairs)==55
    def array(a):return torch.as_tensor(a,device=device,dtype=torch.long)
    return array(flank),array(pole),array(allpairs).T.contiguous(),array(core)


def scale(x,g):
    i,j=g[2].unbind()
    return rms(x.index_select(1,i)-x.index_select(1,j))


def flat(v):
    return v.flatten(1)


def strengths(x,g):
    # Empirical estimates only on the observed flanks. None of these
    # ratios require the unobserved scale of the internal response.
    def norm(q):return rms(flat(q))
    def cos(a,b):return corr(flat(a),flat(b))
    def log(a,b):return (norm(a)/norm(b)).log().clamp(-11.,8.)
    v=x-x[:,:1]
    v=v-v.mean(1,True)
    level=rms(v)
    d=scale(v,g)
    y=v.index_select(1,g[0]).reshape(-1,4,2,2,4)
    z=v.index_select(1,g[1]).reshape(-1,2,2,2)
    u=y[:,1:]-y[:,:-1]
    ds=z[:,1]-z[:,0]
    bend=u[:,1:]-u[:,:-1]
    grad=y[:,:,:,0]-y[:,:,:,1]
    slope=y[:,:,:,:,1:]-y[:,:,:,:,:-1]
    slow=y[...,0]+y[...,3]-y[...,1]-y[...,2]
    heat=grad[:,1:]-grad[:,:-1]
    flow=u[:,:,:,:,1:]-u[:,:,:,:,:-1]
    f=u[:,:,:,0]
    b=u[:,:,:,1]
    odd=(y[:,:,0]-y[:,:,1])*.5
    even=(y[:,:,0]+y[:,:,1])*.5
    diff=odd-odd.mean((1,2,3),True)
    low=slope.mean(-1)
    a=abs(u.flatten(1)).amax(1,True)
    zeta=abs(y.flatten(1)).amax(1,True)
    hm=y.mean(2)
    # An imposed stationary vertical gradient is compatible with a
    # rapidly moving fluctuation, even if its field amplitude is tiny.
    return torch.cat([(.71*log(d,v)).clamp(-7.,2.),log(bend,u),cos(u[:,1:],u[:,:-1]),
         cos(y[:,:,:,0],y[:,:,:,1]),cos(f,b),cos(f[:,1:],b[:,:-1]),cos(f[:,:-1],b[:,1:]),
         cos(y[:,:,0],y[:,:,1]),cos(u[:,:,0],u[:,:,1]),log(grad,slope)*.44,
         log(grad,v)*.43,log(slope,v)*.43,log(slow,slope)*.6,
         log(heat,u)*.54,log(flow,u)*.54,log(ds,u)*.33,log(u[:,-1],u[:,0])*.48,
         log(even,odd)*.38,log(diff,odd)*.36,log(f,b)*.47,
         log(u.mean((2,3,4)),u)*.36,log(u[:,-1].mean(-1),u[:,-1])*.36,
         a/d*.18,zeta/level*.18,cos(hm[:,1:],hm[:,:-1]),
         cos(grad[:,1:],grad[:,:-1]),log(low,slope)*.44,
         log(ds.mean(-1),ds)*.41],1),d


def local_actions(p,g,d):
    # Maps on a 4 by 4 square. Resolve constant, normal,
    # along-face and interaction modes separately.
    v=p.index_select(1,g[3]) if p.shape[1]==160 else p
    z=v/d
    a=z.reshape(-1,4,4)
    m=a.mean((1,2),True)
    b=a.mean(1,True)
    c=a.mean(2,True)
    band=torch.stack([m.expand_as(a),(b-m).expand_as(a),
                      (c-m).expand_as(a),a-b-c+m],1).flatten(2)
    return z,band


def compress(v):
    return (v.abs().log1p()*v.sign()).clamp(-4.,4.)


def features(x,p,g,base=None):
    if base is None:base=strengths(x,g)
    f,d=base
    z,b=local_actions(p,g,d)
    level=rms(z)
    share=rms(b)[:,:,0]/level
    if p.shape[-1]==160:
        v=p.reshape(-1,4,4,10)/d[:,None,None]
        u=v[:,:,:,3:7]
        wave=u[:,1:]-u[:,:-1]
        outer=v[:,:,:,0]-v[:,:,:,-1]
        terms=torch.cat([compress(rms(flat(v))),corr(flat(u[:,1:]),flat(u[:,:-1])),
                         corr(flat(v[:,:,:,:-1]),flat(v[:,:,:,1:])),
                         compress(rms(flat(outer))),compress(rms(flat(wave)))],1)
    else:
        terms=p.new_zeros(len(x),5)
    return torch.cat((f,torch.log(.025+level),share*.6,terms*.64),1),z,b,d

def actions(z,b,style="Bands"):
    # Gain per unit length for the base direction and orthogonal parts.
    if style=="Ray":return z[:,None]
    if style=="Mean":return torch.cat([b[:,:1],b[:,1:].sum(1,True)],1)
    if style=="Axis":return torch.cat([b[:,:2],b[:,2:].sum(1,True)],1)
    return b


def metric(desc):
    # The same coefficients are used for each fitted method.
    w=desc.new_ones(desc.shape[-1])
    w[:2]=2.
    w[2:9]=1.15
    w[9:16]=1.26
    w[28]=1.22
    return w


def record(z,b,y,d,style):
    a=actions(z,b,style)
    src=y/d
    # Normalize by a local difficulty estimate computed without truth.
    norm=.33+.63*rms(z)
    yy=(src/norm).square().mean(1,True)
    xy=(a*src[:,None]).mean(-1)/norm.square()
    xx=a.square().mean(-1)/norm.square()
    return torch.cat([yy,xy,xx],1)


def library(x,p,y,g=None,style="Bands",base=None):
    if g is None:g=geometry(x.device)
    if y.shape[1]==160:y=y.index_select(1,g[3])
    desc,z,b,d=features(x,p,g,base)
    w=metric(desc)
    if style=="Sensors":w[28:]=0.
    key=(desc*w).float()
    energy=record(z,b,y,d,style)
    if not bool(torch.isfinite(key).all() and torch.isfinite(energy).all()):
        raise ValueError("nonfinite calibration")
    return (key,w,energy)


def neighbors(q,lib,top,temp):
    key,w,energy=lib
    u=(q*w).float()
    # Distances in FP32. Apply double precision to the action problem.
    dist=(key.square().sum(-1)[None]+u.square().sum(-1,True)-2.*(u@key.T)).clamp_min(0.)
    d,i=dist.topk(top,largest=False,dim=1)
    delta=(d-d[:,0:1]).double()
    level=(delta[:,top//3:top//3+1]*temp).clamp_min(.12)
    weights=(-delta/level).softmax(-1)
    e=energy.index_select(0,i.flatten()).view(len(q),top,-1)
    return e,weights,d[:,0:1].double().sqrt(),d[:,-1:].double().sqrt()


def evaluate(e,a):
    q,xy,xx=e[:,:,:1],*e[:,:,1:].chunk(2,-1)
    # Cancel a common squared term before taking the difference.
    gain=(a[:,None]*(2.*xy-a[:,None]*xx)).sum(-1)
    r=q[:,:,0].clamp_min(0.).sqrt()
    risk=(q[:,:,0]-gain).clamp_min(0.).sqrt()
    value=gain/(r+risk).clamp_min(1.e-12)
    size=(a[:,None].square()*xx).sum(-1).clamp_min(0.).sqrt()
    return value,size,risk


def optimize(e,w,penalty=.02,steps=7,smooth=.015,negative=.30):
    xy,xx=e[:,:,1:].chunk(2,-1)
    weight=w.unsqueeze(-1)
    a=torch.zeros_like(xy[:,0])
    # Positive diagonal in this orthogonal basis. Updating the
    # quadratic majorizer decreases the smoothed convex objective.
    for _ in range(steps):
        val,cost,risk=evaluate(e,a)
        f=weight*torch.rsqrt(risk.square()+smooth*smooth).unsqueeze(-1)
        u=penalty*weight*torch.rsqrt(cost.square()+smooth*smooth).unsqueeze(-1)
        lhs=((f+u)*xx).sum(1)+.003
        rhs=(f*xy).sum(1)+.001
        a=(rhs/lhs).clamp(-negative,1.38)
    return a


def solve(z,b,d,desc,lib,style,top=176,temp=1.15,penalty=.023):
    e,w,near,outer=neighbors(desc,lib,top,temp)
    a=optimize(e,w,penalty,negative=.72 if style=="Minus"else .30)
    if style=="Fixed":a=torch.ones_like(a)
    elif style=="Positive":a=a.relu()
    field=actions(z,b,style)
    val,size,risk=evaluate(e,a)
    expectation=(w*val).sum(1,True)
    strength=(w*size).sum(1,True)
    price=expectation/strength.clamp_min(1.e-9)
    # A contamination fraction of rho can erase the empirical gain
    # if the unfavorable utility per unit reaches -1.
    radius=price.relu()/(1.+price.relu())
    support=(w.square().sum(1,True)).reciprocal()
    prob=(w*(val>0.).double()).sum(1,True)
    view=(field*a[:,:,None]).sum(1)
    # Exterior displacement from the source neighborhood. Diagnostics
    # expose both distances separately from the decision.
    if style=="Cautious":
        gate=((radius-.014)/.061).clamp(0.,1.)*((5.3-near)/1.9).clamp(0.,1.)
        view=view*gate
        prob=prob*(gate>0.)
    if style=="Selective":
        keep=((radius>.053)&(near<3.7)).double()
        view=view*keep
        prob=keep*prob
    diagnostics=torch.cat([prob,price,near,outer,support,expectation,strength,radius,a],1)
    return view*d,diagnostics


@torch.no_grad()
def read(x,p,lib,style="Bands",batch=384,base=None,**kw):
    g=geometry(x.device)
    out=[]
    for i in range(0,len(x),batch):
        b=slice(i,i+batch)
        context=None if base is None else tuple(a[b]for a in base)
        f,z,v,d=features(x[b],p[b],g,context)
        out.append(solve(z,v,d,f,lib,style,**kw))
    return tuple(torch.cat(a,0)for a in zip(*out))


def check():
    torch.set_num_threads(1)
    torch.manual_seed(366171)
    x=torch.randn(245,75,dtype=torch.float64)
    p=torch.randn(245,160,dtype=x.dtype)
    g=geometry("cpu")
    u,a,b,d=features(x,p,g)
    torch.testing.assert_close(b.sum(1),a)
    torch.testing.assert_close(b.square().sum((1,2)),a.square().sum(1))
    y=p.index_select(1,g[3])*.71
    lib=library(x,p,y,g)
    coefs=torch.rand(len(x),4,dtype=x.dtype)
    h,s,e=evaluate(lib[-1][:,None],coefs)
    n=.33+.63*rms(a)
    torch.testing.assert_close(e,rms(y/d-(b*coefs[:,:,None]).sum(1))/n)
    goal,diag=read(x,p,lib)
    assert (goal-y).square().mean()<.004
    torch.testing.assert_close(read(.33*x+.6,.33*p,lib)[0],goal*.33,atol=1.e-5,rtol=1.e-4)
    left=read(x[[4,1,5]],p[[4,1,5]],lib)[0]
    torch.testing.assert_close(left,goal[[4,1,5]],atol=1.e-5,rtol=1.e-4)
    q=read(x[:3]*0.,p[:3]*0.,lib)
    assert not q[0].count_nonzero() and torch.isfinite(q[1]).all()
    assert diag[:,7].min()>.45
    print("orthogonal and individual checks",len(x),goal.shape)
