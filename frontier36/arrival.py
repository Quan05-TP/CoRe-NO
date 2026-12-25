"""Estimate an unresolved front using arrival geometry shared across scales.

A dictionary samples projected slowness, curvature, peak time, width,
temporal derivative and a single delayed copy. Infer a low-rank
weighted posterior from only the visible flank history. No exact
direction, propagation speed, solver, clocks, source waveform, delay,
noise or sampling rate is supplied on an evaluation row. On training
simulations retain systematic failures and expose them to calibration.
"""
import math
import numpy as np
import torch
from inverse29.generators import grid
from relay34.material import MODE


def points(device):
    return torch.tensor(grid(MODE),device=device,dtype=torch.float64)


def draw(n,device,seed=369217):
    u=torch.quasirandom.SobolEngine(11,scramble=True,seed=seed).draw(n,dtype=torch.float64).to(device)
    a=u[:,0]*math.tau
    speed=(u[:,1]*1.43-.73).exp()
    length=(1.-u[:,2].square()).sqrt()/speed
    # Includes a subpopulation with a nearly planar front.
    radius=(u[:,3]*3.82+2.18).exp()
    center=-8.+16.*u[:,4]
    band=.48+2.59*u[:,5]
    return torch.stack((a.cos()*length,a.sin()*length,length.reciprocal(),
              radius,center,band,u[:,6],u[:,7],u[:,8],u[:,9],u[:,10]),-1)


def trajectory(param,loc,style="Full"):
    sx,sy,speed,radius,center,band,tilt,spread,skew,early,z=param.split(1,1)
    x,y,t=loc.T
    along=x*sx+y*sy
    inv=(radius*speed).reciprocal()
    # Curvature of the circular section is nonnegative. Use rational
    # differencing to avoid cancellation for a distant source.
    radial=x*x+y*y
    bend=(radial*inv-2.*along)/(1.+(1.+radial/radius.square()-2.*along*speed/radius).clamp_min(.0001).sqrt())
    if style=="Flat":bend=-along
    if style=="Back":
        # Reverse the sensor-to-interior travel only at the targets.
        bend=torch.cat((bend[:,:75],-bend[:,75:]),1)
    delay=center+bend
    phase=(t-delay)*band
    amp=(1.+bend*speed/radius).clamp_min(.5).reciprocal()
    return phase,amp


def paths(v,param,style="Full"):
    phase,amp=trajectory(param,v,style)
    a,b,c,p,e=param[:,6:].split(1,1)
    def pulse(q):
        # Low-pass and band-pass templates. Ramp down before truncation.
        v=q/math.pi
        mask=.5+.5*torch.cos(math.pi*(v/4.).clamp(-1.,1.))
        g=torch.sinc(v)*mask
        h=(-.16*q.square()).exp()
        wave=h*q.cos()
        odd=h*q.sin()
        source=torch.where(c>.66,wave,g)
        partner=torch.where(c>.66,odd,torch.sinc(v-1.)*mask)
        return source,partner
    first,second=pulse(phase)
    third,fourth=pulse(phase-(1.8+7.5*b))
    return torch.stack((first*amp,second*amp*(.22+.92*a),
                         third*amp*(.045+.44*p),fourth*amp*(.03+.28*p)),1)


def cov(v,param,style):
    q=paths(v,param,style)
    x=q[:,:,:75]
    x=x-x.mean(2,True)
    target=q[:,:,75:235]-q[:,:,235:]
    other=paths(v,param,"Back")
    control=other[:,:,75:235]-other[:,:,235:]
    eps=(.039+.29*param[:,10]).square()
    if style=="Loud":eps=eps+.22**2
    eye=torch.eye(x.shape[1],device=q.device,dtype=q.dtype)
    ch=torch.linalg.cholesky(x@x.transpose(1,2)+eps[:,None,None]*eye)
    inv=torch.linalg.solve_triangular(ch,eye.expand_as(ch),upper=False)
    log=2.*ch.diagonal(dim1=1,dim2=2).log().sum(1)-x.shape[1]*eps.log()
    return inv@x,inv@target,inv@control,log


@torch.no_grad()
def build(n=32768,device="cpu",style="Full",batch=1024):
    v=points(device)
    p=draw(n,device)
    features=[cov(v,b,style)for b in p.split(batch)]
    x,y,r,d=[torch.cat(z)for z in zip(*features)]
    assert torch.isfinite(x).all()and torch.isfinite(y).all()
    return (x.float().flatten(0,1).T.contiguous(),y.float(),r.float(),d.float(),p.float())


def estimate(x,bank,temperature=.4,keep=32):
    mat,y,reverse,penalty,param=bank
    a=x-x[:,:1]
    a=a-a.mean(1,True)
    scale=torch.linalg.vector_norm(a,dim=1,keepdim=True).clamp_min(1.e-23)
    v=(a/scale)@mat
    v=v.reshape(len(x),-1,4)
    power=v.square().sum(-1)
    log=-.5*(penalty+74.*torch.log((1.-power).clamp_min(1.e-6)))
    p,j=log.topk(keep,1)
    weights=(temperature*p).softmax(1)
    alpha=v.gather(1,j[:,:,None].expand(-1,-1,4))
    b=j.flatten()
    beta=alpha.reshape(-1,1,4)
    def apply(z):
        pred=(beta@z.index_select(0,b)).reshape(len(x),keep,160)
        mean=(weights[:,None]@pred)[:,0]
        var=(weights*(pred-mean[:,None]).square().mean(-1)).sum(1,True)
        return scale*mean,var
    mean,var=apply(y)
    alt,_=apply(reverse)
    angle=param[:,:2].index_select(0,b).reshape(len(x),keep,2)
    norm=torch.linalg.vector_norm(angle,dim=-1,keepdim=True)
    unit=angle/norm
    direction=(weights[:,None]@unit)[:,0]
    pace=(weights[:,None]@angle)[:,0]
    peak=power.amax(1,True)
    prob=(p*temperature).logsumexp(1,True)-(log*temperature).logsumexp(1,True)
    aux=torch.cat([peak,p[:,:1],weights.square().sum(1,True),prob.exp(),
                   var.sqrt()*scale,direction,pace],1)
    return mean,alt,aux


@torch.no_grad()
def predict(x,bank,temp=.4,batch=128,keep=32):
    records=[]
    for start in range(0,len(x),batch):
        a=torch.as_tensor(x[start:start+batch],device=bank[0].device,dtype=torch.float32)
        z=estimate(a,bank,temp,keep)
        records.append(tuple(v.cpu().numpy()for v in z))
    return tuple(np.concatenate(m)for m in zip(*records))


def check():
    torch.manual_seed(368799)
    torch.set_num_threads(1)
    loc=points("cpu")
    bank=build(384)
    h=draw(384,"cpu")
    use=paths(loc,h)
    a=use[:,0,:75]
    b=(a.square().mean(1)>.04)
    x=a[b][:12].float()
    y=(use[b][:12,0,75:235]-use[b][:12,0,235:]).float()
    p,r,c=estimate(x,bank,.7)
    assert (p-y).square().mean()<(r-y).square().mean()
    q,_,aux=estimate(x*1.1+.5,bank,.7)
    torch.testing.assert_close(p*1.1,q,atol=1.e-4,rtol=.0003)
    a,_,_=estimate(torch.zeros_like(x),bank)
    assert not a.count_nonzero()
    j=bank[0].T.view(384,4,75).mean(2)
    assert j.abs().max()<1.e-6
    assert (c[:,0]<=1.).all()
    print("on-grid phase",float((p-y).square().mean()),float((r-y).square().mean()))
