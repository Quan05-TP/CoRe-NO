"""Learn a continuation of the signed risk curve from disjoint simulations.

For each source row i define a unit field e_i, and rms amplitude m_i of the
current provisional update. Define D_i(a) = <a u_i - y_i, u_i>/||a u_i-y_i||.
For a in [0,1], D_i is monotone. It is negative if a longer step helps.
A source regressor estimates D at a bank of fractions, an increasing
rearrangement imposes monotonicity, and the root gives an observable step.
No query contributes to fitting. The training scale depends on x only.
"""
import torch
from . import potential as P,transfer as U
from escape30.laws import rms,cosine,bound
from inverse29.stage import subset,joined


def signature(h,r,p,d,v):
    g=h[0]
    rate=g[:,:1]
    cfg=h[6]
    y=p/rate
    net=bound(v[0].double()/rate,rate.new_tensor(4.))
    edge=bound(h[10]/rate,rate.new_tensor(4.))
    proxy=r[:,:16]/rate
    q=r[:,16:]
    w=h[15][:,16:32]/rate
    spec=(.46-g[:,2:3]).mul(12.).sigmoid()
    level=g[:,2:3].clamp_min(.00001).log().clamp(-9.,1.)
    source=torch.cat([level,g[:,3:5],g[:,9:11],g[:,12:14],
                g[:,5:8],cfg[:,[0,3]],d[:,[0,5,6]]],1)
    # Projections on the two orthogonal strip directions and the
    # scale of the proposed move in units of exterior change.
    a=y.view(-1,4,4)
    mean=a.mean((1,2))[:,None]
    u=a.mean(1)-mean
    b=a-a.mean(1,keepdim=True)
    power=torch.cat([mean.abs(),rms(u),rms(b.flatten(1))],1)/rms(y)
    amp=torch.cat([rms(y),rms(net),rms(edge),rms(w),
           rms(net-y),rms(proxy),rms(net-w),d[:,3:5]],1).mul(2.).asinh()
    align=torch.cat([cosine(y,net),cosine(y,edge),cosine(y,w),cosine(y,proxy),
        cosine(proxy,net),cosine(net,edge),cosine(net,w),cosine(proxy,edge)],1)
    props=torch.cat([q[:,0:8],q[:,8:10].abs(),q[:,10:]],1)
    return torch.cat([source,power,amp,align,props,spec,amp*spec],1).clamp(-9.,9.)


def derivative(a,y,rate,count=17):
    u=a/rate
    t=y.double()/rate
    m=rms(u)
    j=torch.arange(count,dtype=u.dtype,device=u.device)[None]/(count-1)
    d2=t.square().mean(1,keepdim=True)+.012**2
    ip=(t*u).mean(1,keepdim=True)
    q=m.square()
    size=(j*(j*q-2.*ip)+d2).clamp_min(.012**2).sqrt()
    grad=(j*q-ip)/size
    win=(2.*ip>q).double()
    return torch.cat([grad,win],1)


def normalize(z,stat=None):
    if stat is None:stat=(z.mean(0),z.std(0).clamp_min(.025))
    return ((z-stat[0])/stat[1]).clamp(-3.,3.),stat


def encode(x,w):
    v=x@w
    root=w.size(1)**-.5
    return torch.cat([v.cos()*root,v.sin()*root,x*(.33/x.size(1)**.5),
                      x[:,:1]*0.+.2],1)


def learn(features,target,n=512,penalty=.16):
    x,stats=normalize(features)
    g=torch.Generator(device="cpu").manual_seed(313981)
    z=torch.randn(x.size(1),n,dtype=torch.double,generator=g).to(x)
    phase=(torch.arange(n,device=x.device,dtype=x.dtype)/(n-1))
    w=z*(.45*torch.exp(phase*2.25)/x.size(1)**.5)
    h=encode(x,w)
    m=h.T@h
    key=torch.linalg.cholesky(m+penalty*torch.eye(len(m),device=x.device))
    alpha=torch.cholesky_solve(h.T@target,key)
    return stats,w,key,alpha


def evaluate(features,reg):
    stats,w,key,alpha=reg
    a=normalize(features,stats)[0]
    h=encode(a,w)
    solution=h@alpha
    novelty=((h@torch.cholesky_inverse(key))*h).sum(1,keepdim=True)
    return solution,novelty


def root(pred,margin=0.):
    # Sorting preserves order when the fitted derivative is already
    # monotone. It can only reduce squared error to a monotone sequence.
    v=pred[:,:-1].sort(dim=1).values+margin
    m=v.size(1)-1
    j=(v[:,:-1]<0.).sum(1,keepdim=True).clamp(1,m)
    a=v.gather(1,j-1)
    b=v.gather(1,j)
    frac=(-a/(b-a).clamp_min(1.e-14)).clamp(0.,1.)
    return ((j-1)+frac)/m
