"""H214. Independent numerical probes. No response files are opened."""
import sys,torch,numpy as np
from pathlib import Path
from . import kernel208 as k,engine206 as w,linear202 as l,engine200 as u,engine197 as e
from .registry import ar,table
from .report69 import archive
D=torch.double
dev="cuda"


def run(root,home):
    torch.manual_seed(214013)
    rows=[]
    def check(name,val,tol,grid=0):
        v=float(val.abs().max())
        rows.append(dict(grid=grid,probe=name,residual=v,tolerance=tol,passed=int(v<tol)))
        print(grid,name,"%.4g"%v,flush=True)
    def rand(*shape):return torch.randn(*shape,device=dev,dtype=D)
    def eye(n):return torch.eye(n,dtype=D,device=dev)
    # Dense joint solve vs elimination with a nuisance initial field.
    p=95
    A=rand(5,170,p+e.F)
    G=A.mT@A+.002*eye(p+e.F)
    rhs=rand(5,p+e.F,1)
    via,S,Z,h,d=e.factor(G,rhs,p)
    direct=torch.linalg.solve(G,rhs)
    check("eliminate",via-direct,1.e-11)
    # Compensated law response must equal the joint law-dependent component.
    B=rand(5,16,p+e.F)
    check("compensate",B@direct-B[:,:,:p]@h-(B[:,:,p:]-B[:,:,:p]@Z)@torch.linalg.solve(S,d),1.e-11)
    # Exact deletion of all readings sharing a single current location,
    # compared with solving each complementary problem from scratch.
    ii,jj=k.keys(14,dev)[-2:]
    b,m,ages=2,2,8
    a=rand(b,ages,75,51)
    Q=a@a.mT+eye(75)/80.
    err=rand(b,m,ages,75)
    inv=torch.linalg.inv(Q)
    v=(inv[:,None]@err[...,None])[...,0]
    out=torch.zeros_like(err)
    explicit=torch.zeros_like(err)
    groups=(torch.stack([ii[:9],jj[:9],torch.arange(9,device=dev)],1),torch.stack([ii[9:],jj[9:]],1))
    for ids in groups:
        block=inv[:,:,ids[:,:,None],ids[:,None,:]]
        out[...,ids]=torch.linalg.solve(block[:,None],v[...,ids][...,None])[...,0]
        for at in ids:
            keep=torch.ones(75,dtype=torch.bool,device=dev)
            keep[at]=False
            Z=Q[...,keep,:][...,keep]
            a0=torch.linalg.solve(Z[:,None],err[...,keep,None])
            explicit[...,at]=err[...,at]-(Q[...,at,:][...,keep][:,None]@a0)[...,0]
    check("delete_all_33",out-explicit,1.e-9)
    # Check actual end-to-end independence under replacement of the other
    # request and the other trajectory, using artificial smooth fields.
    for n in (64,128,160):
        ids,oi,oj,params,lib,R,risk,prior,loo=k.build(dev,n)
        # Reconstruct the covariance on the 33+16 block only. Independently
        # solve the augmented unknown-mean kriging system with an intercept.
        coords=e.d.short.l.array(14)[0][oi.cpu().numpy(),:2]
        xy=torch.tensor(np.vstack([coords,e.d.short.l.CORE]),device=dev)
        delta=(xy[:,None]-xy[None])%n
        u0=torch.fft.fftfreq(n,device=dev,dtype=D)*2*np.pi
        x,y=torch.meshgrid(u0,u0,indexing="ij")
        l0,o,ax,noise=params[:,:,None,None].unbind(1)
        f=x.square()+y.square()
        g=.5*f*l0.square()
        angle=(ax-1.)*(np.pi/4.)
        shape=torch.where(ax==0,f,(x*angle.cos()+y*angle.sin()).square())
        cov=torch.where(o==3,(1.+g/2.).pow(-2.7),torch.exp((-g).clamp_min(-100.)))
        cov*=torch.where(o==1,shape,torch.where(o==2,f.square(),torch.ones_like(f)))
        cov[:,0,0]=0.
        cov=torch.fft.ifft2(cov/cov.sum((1,2),True),norm="forward").real
        full=cov[:,delta[:,:,0],delta[:,:,1]]
        M=full[:,:33,:33]+noise*eye(33)
        F=full[:,33:,:33]
        Y=full[:,33:,33:]
        sys0=torch.nn.functional.pad(M,(0,1,0,1),value=1.)
        sys0[:,33,33]=0.
        ref=torch.linalg.solve(sys0,torch.nn.functional.pad(F,(0,1),value=1.).mT)[:,:33].mT
        check("kriging_weights",ref-R,2.e-5,n)
        posterior=Y-ref@F.mT-F@ref.mT+ref@M@ref.mT
        center=eye(16)-1./16
        tr=lambda m:(center@m@center).diagonal(dim1=-2,dim2=-1).sum(-1)
        check("contrast_variance",(tr(posterior)/tr(Y)).clamp(0.,1.)-risk,2.e-5,n)
        # Symbol derivative at fixed initial state, compared with symmetric
        # differences. Include a scalar DC component with growth.
        ix0,ix,freq,wt,ph,when=l.locations(dev,n,4)
        time=rand(240).abs()*3.
        beta=rand(3,6)*.1
        beta[:,:2]+=1.
        coeff=rand(3,1+len(freq)*2)
        def mat(z):return l.train_design(z,time,ph[:240],freq)
        J=l.derivatives(beta,time,freq,coeff,mat(beta))
        step=1.e-6
        ref=torch.stack([((mat(beta+dx)-mat(beta-dx))@coeff[...,None])[...,0]/(2.*step)for dx in eye(6)*step],-1)
        check("symbol_jacobian",(J-ref)/(1.+ref.abs()),1.e-7,n)
    xy,uniq,p,_,_=e.d.layout(128)
    xy=torch.as_tensor(xy,dtype=D,device=dev)
    phase=(xy[:,0]+xy[:,1]*2.)*(2.*np.pi/128.)
    h=(phase.sin()+.25*(phase*.5).cos())[None]*torch.exp(-.012*xy[:,2])[None]+.0001*rand(2,len(xy))
    q=.1*rand(2,2,75)
    h2=h.clone()
    h2[1]*=.8
    q2=q.clone()
    q2[:,1:]*=3.
    q2[1]*=.05
    for name,mod in (("kernel",k),("linear",l),("nonlinear",u),("spectrum",w)):
        base=mod.solve(h,q,128)[0]
        after=mod.solve(h2,q2,128)[0]
        check("replacement_"+name,base[0,0]-after[0,0],1.e-7,128)
    table(root/"audit.csv",rows)
    archive(home,root,["audit.csv"],"pack214_")
    assert all(r["passed"]for r in rows)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
