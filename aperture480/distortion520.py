"""Learn the response of an unknown instrument in the quotient by delay and gain.

The nuisance is represented as a short, shared but sensor-dependent response.
Extract channelwise log spectral shape and score candidate inverse filters on
source signals. The estimator never sees an injected tap, setting or a test
reference. Training targets are the effect on measured *training* responses.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from guard517 import spectrum
from closure import frame
from reliability import transform

def channels(n,c,device,gen):
    """Band-limited causal interference with variable channel coherence.

    The main pulse shares energy with 1-4 weak delayed pulses. Some examples
    instead use a diffuse signed impulse, and others have no spectral change.
    All draws are independent of record content.
    """
    def r(*shape):return torch.rand(*shape,generator=gen,device=device)
    def z(*shape):return torch.randn(*shape,generator=gen,device=device)
    extra=r(n,1,1)
    taps=torch.arange(4,device=device)
    w=(r(n,1,4)+.04).square()*(taps<(r(n,1,1)*4).ceil().clamp_min(1))
    w=w/w.sum(2,keepdim=True)
    w=w*torch.where(r(n,1,4)<.2,-1.,1.)
    delay=1.+r(n,1,4)*29.
    jitter=(r(n,1,1)*3.4)*z(n,c,4)
    correlated=z(n,4,4)*r(n,1,1)*2.5
    angle=frame(c,device)[1:5].T*math.sqrt(c/2.)
    offset=(angle@correlated)*.56+.6*jitter
    d=(delay+offset).clamp(.25,37.)
    u=(.035+.32*r(n,1,1))*(extra>.32)
    # Linear interpolation on a fine time grid prevents artificial aliasing
    # of the transfer templates at the edge of the retained band.
    grid=d*2.
    idx=grid.long()
    f=grid-idx
    a=z(n,c,80)
    diffuse=z(n,1,80)+a*r(n,1,1)*.7
    diffuse[:,:,:4]=0.
    diffuse=diffuse/diffuse.norm(dim=2,keepdim=True).clamp_min(.01)
    pulse=torch.zeros_like(a)
    pulse.scatter_add_(2,idx,w*(1.-f))
    pulse.scatter_add_(2,idx+1,w*f)
    response=torch.where(extra>.85,diffuse,pulse)
    # The prompt component convention depends on whether the source is
    # photon-conserving. Both conventions are included in augmentation.
    prompt=1.-u*torch.where(extra>.85,.5,(r(n,1,1)>.22).float())
    return prompt,u*response

def build(src,seed):
    assert src.ndim==3 and src.size(1)==32
    gen=torch.Generator(device=src.device).manual_seed(seed)
    def r(*shape):return torch.rand(*shape,generator=gen,device=src.device)
    def z(*shape):return torch.randn(*shape,generator=gen,device=src.device)
    for x in src.split(192):
        n,c,k=x.shape
        prompt,p=channels(n,c,x.device,gen)
        h=prompt+torch.fft.rfft(p,n=4060)[:,:,:k]
        # Timing and relative gain are independent nuisance factors.
        a=z(n,c)*r(n,1)*4.
        b=z(n,c)*r(n,1)*.12
        b=b-b.mean(1,keepdim=True)
        v=transform(x,a,b)
        y=v*h
        w=torch.sqrt((x.abs().square().mean(1)+1.e-9))
        w=w/w.square().mean(1,keepdim=True).sqrt()
        yield y,h,w

def features(y):
    m=frame(y.size(2),y.device)[1:25]
    z=spectrum(y)@m.T
    return torch.cat((z.mean(1),z.std(1),z.median(1).values,
                      z[:,1:].sub(z[:,:-1]).square().mean(1).sqrt()),1)

class Causal(nn.Module):
    def __init__(self,n=320,width=160):
        super().__init__()
        self.register_buffer('mu',torch.zeros(1,96))
        self.register_buffer('std',torch.ones(1,96))
        self.layers=nn.Sequential(nn.Linear(96,width),nn.SiLU(),nn.Linear(width,width),
                                  nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,43))
        # Conditioned real basis of the response of causal impulse sequences
        # of length 40. Retain a numerically stable spectral subspace only.
        phase=torch.arange(41,dtype=torch.float64)[:,None]*torch.arange(n,dtype=torch.float64)*(-2*math.pi/2030.)
        atoms=torch.polar(torch.ones_like(phase),phase)
        _,s,v=torch.linalg.svd(torch.view_as_real(atoms).flatten(1),full_matrices=False)
        basis=v*math.sqrt(n)
        basis[s<s.max()*1.e-5]=0.
        self.register_buffer('basis',basis.float())
    def standardize(self,a):
        self.mu.copy_(a.mean(0,keepdim=True))
        self.std.copy_(a.std(0,keepdim=True).clamp_min(.02))
    def forward(self,x):
        raw=self.layers(((x-self.mu)/self.std).clamp(-6.,6.))
        h=(raw[:,2:]*.08)@self.basis
        t=torch.view_as_complex(h.view(len(x),-1,2))
        return t,raw[:,0],raw[:,1]
    def correction(self,y,mode='soft'):
        t,d,e=self(features(y))
        prob=d.sigmoid()
        gain=e.sigmoid()
        # Shrink towards the identity in case of overlap between calibration
        # shift and source structure. Bound the correction at weak bins.
        if mode=='soft':r=prob
        elif mode=='hard':r=((prob-.45)/.39).clamp(0.,1.)
        elif mode=='risk':r=prob*gain
        elif mode=='all':r=torch.ones_like(prob)
        else:raise ValueError(mode)
        v=1.+r[:,None]*t/t.abs().clamp_min(.65)*.65
        return y*v[:,None],prob,gain

def materialize(src,seed):
    batches=[]
    for y,h,w in build(src,seed):
        a=features(y)
        m=h.mean(1)
        p=h.abs().square().mean(1)
        var=(p-m.abs().square()).clamp_min(0.)
        x=(m-1.).abs().square()+var
        pos=(x.mean(1)>.0000001).float()
        optimal=(m.conj()/p.clamp_min(.08)-1.)
        gain=((optimal.abs().square()*p*w.square()).sum(1)/
              (x*w.square()).sum(1).clamp_min(.0001)).clamp(0.,1.)
        batches.append((a,torch.view_as_real(optimal).contiguous(),w,p,pos,gain))
    return tuple(torch.cat(v)for v in zip(*batches))

def train(src,seed=417121,epochs=4,steps=850):
    torch.manual_seed(seed)
    net=Causal(src.size(2)).to(src.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.008,foreach=True)
    rng=torch.Generator(device=src.device).manual_seed(77*seed+11)
    for j in range(epochs):
        a,b,w,p,y,g=materialize(src,seed+541*j)
        if j==0:net.standardize(a)
        for t in range(steps):
            idx=torch.randint(len(src),(256,),device=src.device,generator=rng)
            out,logits,value=net(a[idx])
            delta=(torch.view_as_real(out)-b[idx]).square().sum(2)
            primary=((w[idx].square()+.02)*delta*p[idx]).mean()
            aux=F.binary_cross_entropy_with_logits(logits,y[idx])
            trust=F.mse_loss(value.sigmoid(),g[idx])
            loss=primary+.006*aux+.02*trust
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
            opt.param_groups[0]['lr']=.0025*(.55+.45*math.cos(math.pi*(j+t/steps)/epochs))
            opt.step()
        assert torch.isfinite(loss)
        print('transfer',j+1,float(primary),float(aux),float(trust),flush=True)
    return net.eval()
