"""Independent observation constraints at finer temporal scales.

Construct training precision on fixed, overlapping physical apertures. All
coordinates of a sensor receive the same phase and gain correction across
its blocks. Use a shared Hessian and a shared trial move. No test-dependent
subset or family switch is allowed in the estimator.
"""
from pathlib import Path
import math,sys,time
import torch
from profile546 import precise,harmonic,basis,refine
from closure import Precision,solve,subspace
from reliability import transform,drift
from profiles512 import disparity,sample
from probe520 import data
from effects import publish
from spectral import real

def batches(s,device):
    # Sensor groups interleaved or contiguous; each covers the array exactly.
    m=torch.arange(32,device=device)
    if s=='all':return m.view(1,32)
    p=int(s[1:])
    assert s[0] in 'in' and p in (2,4,8,16)
    return m.view(-1,p)if s[0]=='n'else m.view(p,-1).T.contiguous()

class Ensemble:
    def __init__(self,src,designs,dtype=torch.float64):
        self.dev=src.device
        self.dtype=dtype
        self.cdtype=torch.complex128 if dtype==torch.float64 else torch.complex64
        self.n=max(c[1]for c in designs)
        self.w=torch.arange(self.n,device=src.device,dtype=self.dtype)*(2.*math.pi/2030.)
        self.terms=[]
        for scheme,n,ridge,weight in designs:
            groups=batches(scheme,src.device)
            for ids in groups:
                M=precise(src[:,:,:n].index_select(1,ids),n,ridge)
                M.Q=M.Q.to(dtype)
                M.m=M.m.to(self.cdtype)
                M.w=M.w.to(dtype)
                idx=(ids[:,None]*2+ids.new_tensor([0,1])).flatten()
                self.terms.append((ids,idx,M,weight))

    def energy(self,z):
        value=0.
        for ids,idx,M,weight in self.terms:
            start=getattr(M,'start',0)
            v=z[:,:,start:start+M.n].index_select(1,ids)
            value=value+M.energy(v)*weight
        return value

    def assemble(self,z):
        B=len(z)
        grad=z.real.new_zeros((B,64))
        H=z.real.new_zeros((B,64,64))
        for ids,idx,M,weight in self.terms:
            K,n=len(ids),M.n
            start=getattr(M,'start',0)
            v=z[:,:,start:start+n].index_select(1,ids)
            e=(M.corr(v)@M.Q).view(B,K,-1)
            J=torch.view_as_real(torch.stack((1j*self.w[start:start+n]*v,-v),2)*M.w[:,None,:]).flatten(3)
            g=(J@e[...,None]).flatten(1)
            # The kth receiver owns only 2*n columns of the block diagonal Jacobian.
            U=(J.transpose(0,1).reshape(K,-1,n*2)@M.Q.view(K,2*n,-1))
            U=U.reshape(K,B,2,K,2*n).permute(3,1,0,2,4).reshape(K*B,2*K,2*n)
            V=J.permute(1,0,3,2).reshape(K*B,2*n,2)
            h=(U@V).reshape(K,B,K*2,2).permute(1,2,0,3).reshape(B,2*K,2*K)
            grad[:,idx]+=g*weight
            H[:,idx[:,None],idx[None,:]]+=h*weight
        return grad,H

    def correct(self,y,t,g,space,steps=3,pen=(1.,1.),damping=1.e-5):
        Y=y[:,:,:self.n].to(self.cdtype)
        x=torch.stack((t,g),2).flatten(1).to(self.dtype)
        T,G=space
        L=x.new_zeros(64,len(T)+len(G))
        L[::2,:len(T)]=T.T
        L[1::2,len(T):]=G.T*.08
        prec=x.new_tensor([pen[0],pen[1]/.08**2]).repeat(32)
        def undo(X):
            return Y*torch.exp(-X[...,1::2,None]+1j*self.w*X[...,0::2,None])
        for _ in range(steps):
            grad,H=self.assemble(undo(x))
            b=(grad+x*prec)@L
            A=L.T@(H@L)+L.T@(prec[:,None]*L)
            A=(A+A.mT)*.5
            d=A.diagonal(dim1=1,dim2=2)
            d.add_(damping*d.abs()+.002)
            v=torch.linalg.solve(A,b[:,:,None]).squeeze(-1)@L.T
            scale=torch.maximum(v[:,::2].abs().amax(1)/2.,v[:,1::2].abs().amax(1)/.15)
            v=v/scale.clamp_min(1.)[:,None]
            trial=x[None]-v[None]*x.new_tensor([0.,1.,.4,.12])[:,None,None]
            E=self.energy(undo(trial).flatten(0,1)).view(-1,len(x))
            cost=E+(prec*trial.square()).sum(-1)
            x=trial[cost.argmin(0),torch.arange(len(x),device=x.device)]
        return x[:,::2].float(),x[:,1::2].float()

def exercise():
    torch.manual_seed(56)
    s=torch.randn(280,32,5,dtype=torch.complex64)
    obj=Ensemble(s,[('all',3,.3,1.),('n8',5,.2,.4),('i4',5,.1,.6)])
    z=s[:4].to(torch.complex128)
    g,H=obj.assemble(z)
    assert (H-H.mT).abs().max()<1.e-8
    x=torch.zeros(4,64,dtype=torch.float64,requires_grad=True)
    def apply(a):
        v=z*torch.exp(1j*obj.w*a[:,::2,None]-a[:,1::2,None])
        return obj.energy(v)
    ref=torch.autograd.grad(apply(x).sum()/2.,x)[0]
    assert (ref-g).abs().max()<1.e-8
    v=torch.randn_like(g)
    u=(z-z)*1.
    a=1j*obj.w*v[:,::2,None]-v[:,1::2,None]
    E=(obj.energy(z*a)+obj.energy(-z*a))/2.-obj.energy(u)
    assert ((H@v.unsqueeze(2)).squeeze(2).mul(v).sum(1)-E).abs().max()<1.e-8
    t=g=x.new_zeros((4,32))
    t1,g1=obj.correct(z,t,g,harmonic(4,s.device))
    assert (apply(torch.stack([t1,g1],2).flatten(1))<=apply(x)+1.e-6).all()
    print('local gate derivatives and shared curvature passed')

def study(root,task):
    torch.set_num_threads(6)
    start=time.monotonic()
    exercise()
    assert task in ('sv','sm')
    source=data(root.parent,task,'train')
    train=source[:10500]
    keys=[('h4','smooth5'),('free','independent2'),('free','mix'),('piece','sector2')]
    ids=torch.arange(40)+13690
    target=source[ids]
    W=[Precision(train,n,2.e-7)for n in (12,22,38,56)]
    rows=[]
    def report(tag,mode,kind,y,t,g):
        e=disparity(transform(y,-t,-g),target)
        assert torch.isfinite(e).all()
        row=dict(task=task,kind=kind,model=mode,bank=tag,n=len(target),mean=float(e.mean()),
                   median=float(e.median()),p90=float(e.quantile(.9)))
        rows.append(row)
        print(tag,mode,kind,round(row['mean'],6),round(row['median'],6),'sec',round(time.monotonic()-start,2))
    initial=[]
    for mode,kind in keys:
        y=sample(target,ids,kind,521981)
        u=basis(mode,y.device)
        _,t,g=solve(W,y,u,(1.,1.),'gn',4)
        initial.append((y,u,t,g))
        report('base',mode,kind,y,t,g)
    for tag,designs in (
         ('full80',[('all',80,2.e-8,1.)]),
         ('full120',[('all',120,2.e-8,1.)]),
         ('multi',[('all',64,2.e-8,1.),('i8',220,2.e-8,1.)]),
         ('broad',[('all',64,2.e-8,1.),('n8',240,2.e-8,1.)]),
         ('full160',[('all',160,2.e-8,1.)]),
         ('pairs',[('all',64,2.e-8,1.),('i2',320,2.e-8,1.)])):
        obj=Ensemble(train,designs)
        for (mode,kind),(y,u,t,g) in zip(keys,initial):
            a,b=obj.correct(y,t,g,u,steps=4)
            report(tag,mode,kind,y,a,b)
        del obj
    publish(root/(task+'.csv'),rows)

if __name__=='__main__':study(Path(sys.argv[1]),sys.argv[2])
