"""Compare conditional frequency increments to a dense source profile.

An increment normalizes a multivariate residual after regressing a target
block on the previous frequencies. The operator is fit on training only.
The resulting sparse precision is a modeling choice, not an assertion of
finite-range dependence of the physical spectrum.
"""
import sys,time,math
from pathlib import Path
import torch
from profile548 import Ensemble,exercise
from profile546 import precise,basis
from closure import solve,Precision
from probe520 import data
from profiles512 import sample,disparity
from reliability import transform
from effects import publish

def increment(src,start,parent,step,ridge):
    n=parent+step
    M=precise(src[:,:,start:start+n],n,ridge)
    M.start=start
    # The (child, child) precision block is conditional precision. Form
    # Q[:, child] inv(Q[child,child]) Q[child,:] without inverting twice.
    # This retains the off-diagonal (real-imaginary) terms.
    m=src.size(1)
    ids=torch.arange(m*n*2,device=src.device).view(m,n,2)[:,parent:].flatten()
    K=M.Q.index_select(0,ids)
    L=torch.linalg.cholesky(K.index_select(1,ids))
    W=torch.linalg.solve_triangular(L,K,upper=False)
    M.Q=W.T@W
    return M

class Chain(Ensemble):
    def __init__(self,src,base,stop,parent,step,ridge=2.e-8):
        assert base.n>=parent and (stop-base.n)%step==0
        self.dev=src.device
        self.dtype=torch.float64
        self.cdtype=torch.complex128
        self.n=stop
        self.w=torch.arange(stop,device=src.device,dtype=self.dtype)*(2.*math.pi/2030.)
        def entry(M):
            return torch.arange(32,device=self.dev),torch.arange(64,device=self.dev),M,1.
        self.terms=[entry(base)]
        for k in range(base.n,stop,step):
            self.terms.append(entry(increment(src,k-parent,parent,step,ridge)))

def verify():
    torch.manual_seed(171)
    z=torch.randn(500,32,9,dtype=torch.complex64)
    base=precise(z,4,.1)
    m=Chain(z,base,8,2,2,.1)
    x=z[:3,:,:8].to(torch.complex128)
    J,H=m.assemble(x)
    a=torch.zeros(3,64,dtype=torch.float64,requires_grad=True)
    v=x*torch.exp(1j*m.w*a[:,::2,None]-a[:,1::2,None])
    ref=torch.autograd.grad(m.energy(v).sum()*.5,a)[0]
    assert (ref-J).abs().max()<1.e-8
    assert (H-H.mT).abs().max()<1.e-8
    B=m.terms[1][2]
    M=precise(z[:,:,2:6],4,.1)
    p=torch.arange(4*64).reshape(32,4,2)[:,:2].flatten()
    C=torch.linalg.inv(M.Q)[p[:,None],p[None,:]]
    P=M.Q.clone()
    P[p[:,None],p[None,:]]-=torch.linalg.inv(C)
    assert (B.Q-P).abs().max()<1.e-7
    print('Gaussian conditional increment and multi-band derivatives passed')

def run(root,task):
    assert task in ('sv','sm')
    torch.set_num_threads(6)
    tick=time.monotonic()
    verify()
    z=data(root.parent,task,'train')
    src=z[:10500]
    rows=[]
    ids=torch.arange(72)+13311
    target=z[ids]
    warm=[Precision(src,n,2.e-7)for n in (12,22,38,56)]
    options=[('smooth5','h4'),('smooth2','h4'),('independent2','free'),('mix','free'),('sector2','piece')]
    initial=[]
    def report(name,kind,mode,y,t,g):
        e=disparity(transform(y,-t,-g),target)
        assert torch.isfinite(e).all()
        rows.append(dict(task=task,method=name,kind=kind,model=mode,n=len(e),
             mean=float(e.mean()),median=float(e.median()),p90=float(e.quantile(.9))))
        print(name,kind,mode,round(float(e.mean()),6),round(float(e.median()),6),round(time.monotonic()-tick,2))
    for kind,mode in options:
        y=sample(target,ids,kind,1086281)
        u=basis(mode,y.device)
        _,t,g=solve(warm,y,u,(1.,1.),'gn',4)
        initial.append((kind,mode,u,y,t,g))
        report('start',kind,mode,y,t,g)
    base=precise(src,96,2.e-8)
    for label in ('K96','chain8','K176','chain32','K224','K280'):
        if label.startswith('K'):
            obj=Chain(src,base,96,8,8) if label=='K96'else Ensemble(src,[('all',int(label[1:]),2.e-8,1.)])
        else:
            k=int(label[5:])
            obj=Chain(src,base,320,k,32)
        for kind,mode,u,y,t,g in initial:
            a,b=obj.correct(y,t,g,u,steps=4)
            report(label,kind,mode,y,a,b)
        del obj
    publish(root/(task+'.csv'),rows)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
