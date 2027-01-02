"""Learn relative travel time and system response by separable least squares.

Time of origin is not identifiable with free spectral transfer. Fix it at the
centre of the image. The only inputs to calibration are archived training
images and their 32 acquired pressure histories.
"""
from pathlib import Path
import math,time,sys
import numpy as np
import torch
from rangefit import grid,extract,fit,infer
NT=2030

def projection(theta,a,b):
    # angle: direction of the spatial time gradient, r: inverse range.
    angle,rate,r=theta.unbind()
    sin,cos=angle.sin(),angle.cos()
    u=a*cos+b*sin
    v=b*cos-a*sin
    radius2=a*a+b*b
    D=(1+2*r*u+r*r*radius2).clamp_min(.025).sqrt()
    delta=(2*u+r*radius2)/(D+1)
    d=rate*delta
    deriv=torch.stack([rate*v/D,delta,.5*rate*(radius2-delta.square())/D],1)
    return d,D,deriv,u,v

def sensor_design(theta,a,b,omega):
    d,D,dp,_,_=projection(theta,a,b)
    phase=torch.polar(D.rsqrt()[:,None],d[:,None]*omega[None,:])
    return phase,dp

def forward(x,p):
    # [B,P] x complex [P,F] -> [F,B]
    z=x@torch.view_as_real(p).contiguous().flatten(1)
    return torch.view_as_complex(z.view(len(x),-1,2)).T.contiguous()

@torch.no_grad()
def refine(x,y,theta,a,b,kmax,iters,step):
    freq=torch.arange(3,kmax,step,device=x.device)
    omega=-2.*math.pi*freq.float()/NT
    Y=y[:,freq].T.contiguous()
    pow_y=Y.abs().square().sum(1).clamp_min(1.e-9)
    wt=(pow_y/pow_y.mean()).clamp(.15,3.).sqrt()/pow_y
    limit=torch.tensor([.09,16.,.1],device=x.device)
    for j in range(iters):
        p,J=sensor_design(theta,a,b,omega)
        P=forward(x,p)
        denom=P.abs().square().sum(1,keepdim=True).clamp_min(1.e-8)
        h=(P.conj()*Y).sum(1,keepdim=True)/denom
        e=Y-P*h
        scores=1.-e.abs().square().sum(1)/pow_y
        # Project each derivative orthogonally to the unknown receiver filter.
        z=forward(x,(p[:,:,None]*J[:,None,:]).flatten(1)).view(len(freq),3,len(x))
        z=(z-P[:,None,:]*((P.conj()[:,None,:]*z).sum(-1)/denom)[:,:,None])
        z*=1j*omega[:,None,None]*h[:,None,:]
        gram=(z.conj()@z.transpose(1,2)).real
        rhs=(z.conj()@e[:,:,None]).real
        w=wt[:,None,None]*(.05+scores[:,None,None].clamp_min(0.).square())
        mat=(w*gram).sum(0)
        vec=(w*rhs).sum(0)
        mat.diagonal().add_(.015*mat.diagonal())
        dz=torch.linalg.solve(mat,vec)[:,0]
        theta=theta+.93*torch.max(-limit,torch.min(dz,limit))
        theta[1].clamp_(235.,430.)
        theta[2].clamp_(.025,.60)
    return theta,float(scores.mean())

def basis(th,a,b,k):
    d,D,dp,u,v=projection(th,a,b)
    phi=v/D
    p=[a*0.+1.,u,phi,u*u,phi*phi,u*phi,1./D,u**3,v**3,u*u*v,v*v*u,
       v**4,phi**3,phi**4,phi**6,phi**8]
    B=torch.stack(p[:k],1)
    return d,D.rsqrt(),B/B.square().mean(0).sqrt().clamp_min(.05)

def kernel(th,x,y,nfreq,features,pen=.001):
    a,b=[u.float()for u in grid()]
    d,amp,B=basis(th,a,b,features)
    filters=[]
    for freq in torch.arange(nfreq,device=x.device).split(32):
        p=torch.polar(amp[:,None],(-2.*math.pi/NT)*d[:,None]*freq[None])
        z=(p[:,:,None]*B[:,None]).flatten(1)
        f=forward(x,z).reshape(len(freq),features,len(x)).transpose(1,2)
        gr=f.mH@f
        yy=y[:,freq].T
        rhs=f.mH@yy.unsqueeze(-1)
        scale=gr.diagonal(dim1=1,dim2=2).real.mean(1)[:,None,None]
        h=torch.linalg.solve(gr+pen*scale*torch.eye(features,device=x.device),rhs)
        filters.append(h[:,:,0])
    return torch.cat(filters)

def mapmatrix(th,h):
    a,b=[u.float()for u in grid()]
    d,amp,B=basis(th,a,b,h.size(1))
    z=B@torch.view_as_real(h.T).contiguous().flatten(1)
    filt=torch.view_as_complex(z.view(len(B),-1,2))
    freq=torch.arange(len(h),device=d.device)
    return torch.polar(amp[:,None],(-2.*math.pi/NT)*d[:,None]*freq[None])*filt

def start(p):
    return torch.stack([torch.atan2(p[2],p[1]),
           (.5*p[1:3].norm()/p[0].clamp_min(1).sqrt()).clamp(260.,400.),p.new_tensor(.32)]).float()

def initialize(X,Y,slot,task,src):
    path=src/f'fit{slot}_128.npz'
    if path.is_file():
        with np.load(path)as f:
            if list(f['columns'])==list(range(8*(slot%4),8*(slot%4+1))):
                return torch.from_numpy(f['coeff']).cuda()
    return torch.stack([fit(d,w,128) for d,w in infer(X,Y,128)])

@torch.no_grad()
def run(root,slot):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    task='sv' if slot<4 else 'sm'
    src=root.parent/'preview'/task
    col=list(range(8*(slot%4),8*(slot%4+1)))
    X=extract(src,'pressure',2304)
    wave=extract(src,'signal',2304)[:,col]
    Y=torch.fft.rfft(wave,norm='ortho')/35000.
    init=initialize(X,wave,slot,task,root.parent/'range')
    z=X.flatten(1)
    a,b=[u.float()for u in grid()]
    params=[]
    reports=[]
    t=time.monotonic()
    for j,k in enumerate(col):
        theta=start(init[j])
        y=Y[:,j]
        scores=[]
        for nf,it,h in [(42,8,2),(93,8,3),(189,6,4),(352,5,6)]:
            theta,s=refine(z[:512],y[:512],theta,a,b,nf,it,h)
            scores.append(round(s,4))
        params.append(theta)
        group=[]
        for f in (1,6,12):
            filt=kernel(theta,z[:1536],y[:1536],400,f,.0005)
            mat=mapmatrix(theta,filt)
            yh=forward(z[1536:],mat).T
            err=(yh-y[1536:,:400]).abs().square().sum(0)
            den=y[1536:,:400].abs().square().sum(0)
            group.append([round(float((err[:l].sum()/den[:l].sum()).sqrt()),5)for l in (60,150,400)])
            del mat
        print('geometry',task,k,np.round(theta.cpu().numpy(),5).tolist(),scores,group,round(time.monotonic()-t,1),flush=True)
        reports.append(group)
    with (root/f'phase{slot}.npz').open('xb')as f:
        np.savez(f,columns=col,theta=torch.stack(params).cpu().numpy(),validation=np.array(reports))
    print('end',task,slot,round(time.monotonic()-t,1),np.mean(reports,axis=0).round(6).tolist())

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
