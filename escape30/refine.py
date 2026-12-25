"""Local uncertainty about travel time and wavefront curvature.

Solve for competing propagation paths from the known receiving array.
A coarse bank proposes a handful of paths. Perturb their position, local
speed, incidence angle and Green function onset, re-integrating both
quadratures and their return path at each proposal. Every receiving
position and unknown target share parameters. The discrete proposal
law is an approximation to the distribution of compatible paths.
"""
import torch
from . import spectrum


def grid(mode,device,count=64):
    engine=torch.quasirandom.SobolEngine(8,scramble=True,seed=5892340)
    t=engine.draw(count,dtype=torch.double)
    t=torch.erfinv(2.*t-1.)*(2.**.5)
    t[0]=0.
    return spectrum.grid(mode,device),spectrum.table(device),t.to(device)


def infer(x,bank,n=24):
    U,V,A,d,params=bank
    z=x.double()-x.double().mean(1,keepdim=True)
    h=z.norm(dim=1,keepdim=True).clamp_min(1.e-20)
    a=((z/h)@U).reshape(len(z),-1,4)
    fit=a.square().sum(2)
    ll=-.5*(d[None]+74.*(1.-fit).clamp_min(1.e-8).log())
    val,ix=ll.topk(n,sorted=True)
    return params[ix],val,z/h,h


def expand(p,sobol,factor):
    j=p[:,:,None].expand(-1,-1,len(sobol),-1)
    d,side,sign,c,k,f,t,a,v,h,b,z,noise,ghost=j.unbind(-1)
    u,w,o,e,g,y,r,m=sobol.T
    size=factor*(.24+.76*torch.sigmoid(1.6*m))
    center=c+u*.83*size
    # Jointly perturb origin and speed. Hold the phase near
    # the center independently of the outgoing eikonal slope.
    speed=v*(w*.092*size).exp()
    onset=h+o*.71*size
    angle=b+e*.046*size
    turn=z+g*.124*size
    nu=noise*torch.exp(y*.47*size)
    av=a*(r*.07*size).exp()
    correction=(torch.hypot(c,d)/a-torch.hypot(center,d)/av)
    return torch.stack((d,side,sign,center,k,f,t,av,speed,onset+correction,angle,turn,
                        nu.clamp(.012,.31),ghost),-1)


def scan(par,z,grid,flip=False):
    site,values,_=grid
    n,b=par.shape[:2]
    p=par.flatten(0,1)
    a=spectrum.evaluate(p,site,values)
    h=a[:,:,:75]
    h=h-h.mean(2,keepdim=True)
    v=(h.view(n,b,4,75)*z[:,None,None]).sum(3).view(-1,4,1)
    eps=p[:,12].square()
    gram=h@h.transpose(1,2)+torch.eye(4,device=z.device)[None]*eps[:,None,None]
    chol=torch.linalg.cholesky_ex(gram)[0]
    w=torch.cholesky_solve(v,chol)
    f=(w*v).sum((1,2))
    log=2.*chol.diagonal(dim1=1,dim2=2).log().sum(1)-4.*eps.log()
    score=-.5*(log+74.*(1.-f).clamp_min(1.e-8).log())
    def project(Y):
        return (w*(Y[:,:,75:91]-Y[:,:,91:])).sum(1).view(n,b,16)
    y=project(a)
    if flip:
        v=project(spectrum.evaluate(p,site,values,reverse=True))
        y=torch.cat([y,v],2)
    return y,score.view(n,b),f.view(n,b)


def advance(x,bank,grid,n=16,levels=(1.,.37),temp=(.20,.38,.65),flip=False,compress=False):
    p,init,z,h=infer(x,bank,n)
    out=[]
    for i,scale in enumerate(levels):
        q=expand(p,grid[2],scale).flatten(1,2)
        y,score,peak=scan(q,z,grid,flip and i+1==len(levels))
        if flip and i+1<len(levels):
            y=torch.cat([y,torch.zeros_like(y)],2)
        # No use of observations from other shots.
        for t in temp:
            w=torch.softmax(t*score,1)
            mu=(w[:,:,None]*y).sum(1)
            snr=mu[:,:16].square().sum(1)/(w*y[:,:,:16].square().sum(2)).sum(1).clamp_min(1.e-20)
            quality=torch.stack([peak.amax(1),score.amax(1)-init[:,0],w.square().sum(1),snr],1)
            if compress and i+1==len(levels):
                # One conditional mean per parent. Preserve dispersion
                # through the within-family trace of conditional variance.
                m=w.reshape(len(z),n,-1).sum(2)
                step=y[:,:,:16].reshape(len(z),n,-1,16)
                weight=w.reshape(len(z),n,-1)/m.clamp_min(1.e-40)[:,:,None]
                center=(weight[:,:,:,None]*step).sum(2)
                delta=step-center[:,:,None]
                spread=(weight*delta.square().sum(3)).sum(2).sqrt()*h
                packed=torch.cat([m[:,:,None],center*h[:,:,None],spread[:,:,None]],2)
                return torch.cat([mu*h,quality,packed.flatten(1)],1)
            out.append(torch.cat([mu*h,quality],1))
        if i+1<len(levels):
            # Stratify by parent; repeated local generation should not
            # collapse all separated candidate arrivals into one mode.
            best=score.view(len(z),n,-1).argmax(2,keepdim=True)
            p=q.view(len(z),n,-1,q.shape[-1]).gather(2,best[...,None].expand(-1,-1,-1,q.shape[-1]))[:,:,0]
    return torch.stack(out,1)

def refine(x,bank,grid,score,d,raw,reverse):
    # Only refine paths already plausible under the incident model.
    # This mask is per row and depends solely on exterior values.
    keep=(score[:,0]>.70)&(d[:,2]>.36)
    rows=torch.where(keep)[0]
    report=x.new_zeros((len(x),4+48*18),dtype=torch.double)
    if not len(rows):return raw,reverse,report
    def call(t):
        return advance(t,bank,grid,48,(1.,.42,.19,.092,.046),(.096,),True,True)
    v=torch.cat([call(t) for t in x[rows].split(16)],0)
    return (raw.index_copy(0,rows,v[:,:16]),reverse.index_copy(0,rows,v[:,16:32]),
            report.index_copy(0,rows,v[:,32:]))
