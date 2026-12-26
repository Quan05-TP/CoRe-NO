"""Off-grid field projection with exterior-only parameter correction.

A Gaussian packet is localized along one phase coordinate, not clipped
at the edge of a training grid. It represents the local trace of
an acoustic arrival or the motion of a scalar texture. Optimization of
slowness, carrier and width is continuous. No trial outcome or target
spacing is used. The same law is evaluated at every internal site.
"""
import torch
import math
from . import families
from frontier36 import risk


def points(device):
    xyz=families.spacetime(device)
    # Model pressure via levels or an increment field evaluated at t.
    a,b=risk.geometry(device)[2]
    return xyz,torch.cat([a,torch.arange(75,91,device=device)]),b


def draw(n,device,kind="Pulse"):
    v=torch.quasirandom.SobolEngine(9,seed=3851003,scramble=True).draw(n,dtype=torch.double).to(device)
    a=v[:,0]*math.tau
    if kind=="Pulse":
        speed=(v[:,1]*1.98-.55).exp()
        k=(.58+2.15*v[:,2])*(1.-v[:,3].square()).sqrt()
        # Negative temporal frequency is a convention. Training both
        # spatial signs preserves forward and backward incidence.
        omega=-speed*(.58+2.15*v[:,2])
        d=(v[:,4]*2.-1.)*7.2
        width=(1.31+1.92*v[:,5])
        curvature=(v[:,6]-.5)*.14
    else:
        k=(v[:,2]*2.65-2.53).exp()
        k=torch.where(v[:,7]>.73,k*2.,k)
        omega=-(v[:,1]*4.61-4.52).exp()*k
        d=(v[:,4]*2.-1.)*4.2
        width=(1.8+5.9*v[:,5])
        curvature=(v[:,6]-.5)*.058
    return torch.stack((a.cos()*k,a.sin()*k,omega,d,width.log(),curvature),1)


def carrier(theta,xyz,invert=False):
    u,v,t=xyz.T
    k,l,a,b,c,d=theta.unbind(-1)
    # Reverse travel for the forecast only as a diagnostic.
    if invert:t=-t
    r2=(u*u+v*v)/20.
    return (k[...,None]*u+l[...,None]*v+a[...,None]*t+
        b[...,None]+d[...,None]*r2*20.),c[...,None]


def packet(theta,xyz,deriv=False,invert=False):
    # Cosine and an independent quadrature under one envelope.
    h,w=carrier(theta,xyz,invert)
    z=h*(-w).exp()
    g=(-.5*z.square()).exp()
    f=g*h.cos()
    b=g*h.sin()
    p=torch.stack([f,b],-2)
    if not deriv:return p
    q=p*(-h*(-2.*w).exp())[...,None,:]
    slope=q+torch.stack([-b,f],-2)
    return p,slope,p*z.square()[...,None,:]


def solve(a,y,reg):
    # Small ridge around the zero-coefficient field. Optimize amplitude
    # analytically before scoring each trajectory hypothesis.
    h=a@a.transpose(-2,-1)
    eye=torch.eye(2,device=h.device,dtype=h.dtype)
    v=(a@y[...,None]).squeeze(-1)
    m=h+reg*eye
    det=(m[...,0,0]*m[...,1,1]-m[...,0,1].square()).clamp_min(reg**2)
    f=(m[...,1,1]*v[...,0]-m[...,0,1]*v[...,1])/det
    b=(m[...,0,0]*v[...,1]-m[...,0,1]*v[...,0])/det
    z=torch.stack((f,b),-1)
    return z,(z*v).sum(-1)


def features(x,xyz,kind):
    if kind=="Pulse":
        a=x-x[:,:1]
        y=a-a.mean(1,True)
        xy=xyz[0][:75]
    else:
        y=x.index_select(1,xyz[1][:55])-x.index_select(1,xyz[2])
        xy=xyz[0].index_select(0,xyz[1][:55])
    scale=risk.rms(y)
    return y/scale,xy,scale


def build(device="cuda",n=16384):
    data=points(device)
    out=[]
    for kind in ("Pulse","Drift"):
        theta=draw(n,device,kind)
        _,x,_=features(data[0].new_zeros(1,75),data,kind)
        a=packet(theta,x)
        if kind=="Pulse":a=a-a.mean(-1,True)
        eye=torch.eye(2,dtype=a.dtype,device=device)
        r=torch.linalg.cholesky(a@a.transpose(1,2)+eye*.083)
        rows=torch.linalg.solve_triangular(r,a,upper=False)
        out.append((kind,theta,rows.flatten(0,1).T.contiguous().float()))
    return data,out


def local(theta,y,x,kind,ridge=.083,grad=True):
    def center(v):return v-v.mean(-1,True)if kind=="Pulse"else v
    z=packet(theta,x,grad)
    q=center(z[0]if grad else z)
    a,s=solve(q,y[:,None],ridge)
    if not grad:return a,s,None
    def mix(v):return (v*a[...,None]).sum(-2)
    u,v,t=x.T
    dz=mix(z[1])
    dw=mix(z[2])
    # Retain amplitude increments in the least-squares step. This
    # projects shape derivatives off the nuisance amplitude space.
    dk=torch.stack([dz*u,dz*v,dz*t,dz,dw,dz*(u.square()+v.square())],-2)
    J=torch.cat((center(dk),q),-2)
    residual=y[:,None]-mix(q)
    return a,s,(residual,J)


def refine(theta,y,x,kind,steps=6):
    # Use the same trust region for every candidate and all data.
    scale=x.new_tensor([.16,.16,.27,.52,.23,.016,.55,.55])
    if kind=="Drift":scale=scale*x.new_tensor([1.,1.,.48,1.,1.,.5,1.,1.])
    eye=torch.eye(8,device=x.device,dtype=x.dtype)
    first=None
    for i in range(steps):
        alpha,score,(residual,J)=local(theta,y,x,kind)
        if first is None:first=score
        jac=J*scale[:,None]
        G=jac@jac.transpose(-2,-1)+(.31 if i<3 else .075)*eye
        rhs=(jac@residual[...,None]).squeeze(-1)
        rhs[...,6:]-=.083*scale[6:]*alpha
        L,info=torch.linalg.cholesky_ex(G)
        d=torch.cholesky_solve(rhs[...,None],L).squeeze(-1)
        dt=d[...,:6]
        factor=(1.45/dt.norm(dim=-1,keepdim=True).clamp_min(1.e-8)).clamp_max(1.)
        candidate=theta+dt*factor*scale[:6]
        candidate[...,4].clamp_(.01,2.66)
        candidate[...,5].clamp_(-.13,.13)
        u,s,_=local(candidate,y,x,kind,grad=False)
        theta=torch.where(((info==0)&(s>score))[...,None],candidate,theta)
    a,s,_=local(theta,y,x,kind,grad=False)
    return theta,a,s,s if first is None else first


def infer(x,xyz,bank,keep=18,steps=6):
    kind,theta,index=bank
    raw,loc,scale=features(x,xyz,kind)
    y=raw.float()@index
    z=y.unflatten(-1,(-1,2)).square().sum(-1)
    peak,j=z.topk(keep,1)
    start=theta[j]
    h,a,s,initial=refine(start,raw,loc,kind,steps)
    h0,b,_,_=refine(start,raw,loc,kind,0)
    def field(h,a,invert=False):
        q=packet(h,xyz[0][75:],invert=invert)
        t=(q*a[...,None]).sum(-2)
        if kind=="Pulse":return t[...,:16]-t[...,16:]
        return t[...,:16]
    def summarize(value,power):
        fraction=(power/raw.shape[1]).clamp(0.,1.-1.e-9)
        # Power posterior, explicitly allow unresolved motion.
        weights=(-4.1*(1.046-fraction).log()).softmax(1)
        proposal=(weights[...,None]*value).sum(1)
        spread=risk.rms(value-proposal[:,None]).squeeze(-1)
        return proposal,weights,((weights*spread.square()).sum(1,True)).sqrt()
    new,w,u=summarize(field(h,a),s)
    frozen,_,_=summarize(field(h0,b),initial)
    reversed,_,_=summarize(field(h,a,True),s)
    state=torch.cat((initial.amax(1,True)/raw.shape[1],
        s.amax(1,True)/raw.shape[1],w.square().sum(1,True),u,
        risk.rms(new),risk.rms(frozen),risk.rms(new-frozen),
        risk.corr(new,frozen),risk.corr(new,reversed)),1)
    return new*scale,frozen*scale,reversed*scale,state


def predict(x,banks,batch=144,keep=18,steps=6):
    p,models=banks
    out=[]
    for m in models:
        v=[infer(t.double(),p,m,keep,steps)for t in x.split(batch)]
        out.append(tuple(torch.cat(q)for q in zip(*v)))
    return out


def check():
    torch.set_num_threads(1)
    torch.manual_seed(380751)
    xyz,banks=build("cpu",256)
    x=torch.randn(21,75,dtype=torch.double)
    for model in banks:
        k,h,_=model
        y,t,d=features(x,xyz,k)
        a=h[:12]+.008
        p,q,z=packet(a,t,True)
        g=torch.randn_like(a)
        j=1.e-6
        v=(packet(a+j*g,t)-packet(a-j*g,t))/(2.*j)
        delta=t@g[:,:3].T+g[:,3]+(t[:,:2].square().sum(1,True)*g[:,5])
        expected=q*delta.T[:,None,:]+z*g[:,4,None,None]
        torch.testing.assert_close(v,expected,atol=4.e-8,rtol=4.e-7)
        u=infer(x,xyz,model,keep=9)
        b=infer(-1.3*x+.88,xyz,model,keep=9)
        for y,z in zip(u[:3],b[:3]):torch.testing.assert_close(-1.3*y,z)
        assert (u[3][:,1]>=u[3][:,0]-1.e-9).all()
        assert torch.isfinite(u[3]).all()
    print("derivatives and monotone penalized exterior fits pass")
