"""Controlled two-dimensional convection continuation from public initial states.

Finite-dimensional Fourier and polynomial Galerkin projection, integrated
in the ordinary (unweighted) L2 inner product. Normal velocity is clamped,
tangential velocity and temperature perturbation have homogeneous values.
No pressure solve or artificial velocity damping. Evaluations in float64.
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from numpy.polynomial.legendre import leggauss
from scipy.fft import rfft,irfft
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits


PR=.7
REF=64,96
RA=(10000,100000,1000000)
SEEDS=range(67,79)
SOURCE="5119f3e64a8a034daf1ab0fdc1a89b1317d42427"


def bases(n):
    # D spans polynomials of degree < n with zero values, B also
    # imposes zero slopes at both plates. Preserve the source convention.
    e=np.eye(n)
    j=np.arange(n-4)[:,None]
    b=e[:-4]-2.*((j+2)/(j+3))*e[2:-2]+((j+1)/(j+3))*e[4:]
    d=e[:-2]-e[2:]
    return b.T,d.T


def read(path):
    import h5py
    with h5py.File(path,'r')as f:
        w,u=f["U/0"][:]
        q=f["T/0"][:]
    assert u.shape==w.shape==q.shape==(64,49)
    b,d=bases(64)
    w,u,q=b@w[:60],d@u[:62],d@q[:62]
    grad=C.chebder(w)
    np.testing.assert_allclose(grad+u[:-1]*1j*np.arange(49),0.,atol=1.e-9)
    assert max(abs(k[:,48]).max() for k in (u,w,q))<1.e-9
    return w,u,q


def path(ra,seed):
    split="train" if seed==42 else "test"
    assert seed==42 or seed in SEEDS
    assert ra in RA
    return f"data/checkpoints/ra{ra}/{split}/baseline{seed}.chk.h5"


def basis(m,z,w):
    v=C.chebvander(z,len(m)-1)
    _,r=np.linalg.qr((v@m)*w[:,None]**.5)
    a=solve_triangular(r,np.eye(len(r)))
    coeff=m@a
    field=v@coeff
    deriv=v[:,:-1]@C.chebder(coeff)
    second=v[:,:-2]@C.chebder(coeff,2)
    np.testing.assert_allclose(field.T@(w[:,None]*field),np.eye(len(r)),atol=1.e-10)
    return coeff,field,deriv,second


def dot(a,b,w):
    return a.T@(w[:,None]*b)


def apply(m,x):
    return np.einsum("ijk,ki->ji",m,x,optimize=False)


class Channel:
    def __init__(self,ra,dt=.01,size=REF):
        n,m=size
        assert m%2==0 and n>=64 and m>=96 and dt>0.
        self.ra=ra
        self.dt=dt
        self.n=n
        self.m=m
        self.nx=3*m//2
        self.z,w=leggauss((3*n+1)//2)
        self.weight=w
        b,d=bases(n)
        self.cb,B,H,R=basis(b,self.z,w)
        self.cd,D,F,_=basis(d,self.z,w)
        self.B,self.H,self.R,self.D,self.F=B,H,R,D,F
        self.Bt=B.T*w
        self.Ht=H.T*w
        self.Dt=D.T*w
        self.k=1j*np.arange(m//2)
        k2=np.arange(m//2,dtype=float)[:,None,None]**2
        # Velocity mode is (u,w)=(i/k B',B). Multiply momentum by
        # k^2 to remove the zero denominator. k=0 has u only.
        g=dot(H,H,w)
        mass=k2*np.eye(n-4)+g
        stiff=k2**2*np.eye(n-4)+2.*k2*g+dot(R,R,w)
        heat=k2*np.eye(n-2)+dot(F,F,w)
        nu=np.sqrt(PR/ra)
        alpha=1./np.sqrt(PR*ra)
        Euler=lambda A,L:np.linalg.inv(A+.5*dt*L)
        self.mv=Euler(mass,nu*stiff)
        self.mt=Euler(np.eye(n-2),alpha*heat)
        self.mu=Euler(np.eye(n-2),nu*heat[0])
        self.sv=self.mv@(mass-.5*dt*nu*stiff)
        self.st=2.*self.mt-np.eye(n-2)
        self.su=2.*self.mu-np.eye(n-2)

    def initialize(self,state):
        w,u,q=state
        grid=C.chebvander(self.z,63)
        cols=self.m//2
        v=np.zeros((self.n-4,cols),complex)
        a=np.zeros((self.n-2,cols),complex)
        v[:,:48]=(self.Bt@grid)@w[:,:48]
        a[:,:48]=(self.Dt@grid)@q[:,:48]
        mean=(self.Dt@grid)@u[:,0].real
        v[:,0]=0.
        result=v,mean,a
        W,U,T=self.fields(result)
        np.testing.assert_allclose(W[:,:48],grid@w[:,:48],atol=1.e-9)
        np.testing.assert_allclose(U[:,:48],grid@u[:,:48],atol=1.e-9)
        np.testing.assert_allclose(T[:,:48],grid@q[:,:48],atol=1.e-9)
        return result

    def fields(self,state):
        v,mean,a=state
        W=self.B@v
        U=self.H@v
        U[:,1:]*=-1./self.k[1:]
        U[:,0]=self.D@mean
        return W,U,self.D@a

    def tendencies(self,state):
        v,mean,a=state
        W,U,T=self.fields(state)
        zeta=self.R@v
        zeta[:,1:]*=-1./self.k[1:]
        zeta[:,0]=self.F@mean
        zeta-=self.k*W
        # Rotational form discards the kinetic pressure gradient.
        # n_theta = -u d_x(theta) - w d_z(theta) + w/2.
        phys=lambda y:irfft(y,self.nx,axis=1,norm="forward")
        spec=lambda y:rfft(y,axis=1,norm="forward")[:,:self.m//2]
        w,u,r=phys(W),phys(U),phys(zeta)
        fw=spec(r*u)+T
        fu=spec(-r*w)
        fc=spec(-u*phys(self.k*T)-w*phys(self.F@a))+.5*W
        rhs=-(self.k**2)*(self.Bt@fw)-self.k*(self.Ht@fu)
        return rhs,self.Dt@fu[:,0].real,self.Dt@fc

    def step(self,state,prev=None):
        v,h,T=state
        new=self.tendencies(state)
        u=new if prev is None else tuple(1.5*y-.5*x for x,y in zip(prev,new))
        f,g,r=u
        dt=self.dt
        return (apply(self.sv,v)+dt*apply(self.mv,f),self.su@h+dt*(self.mu@g),
                apply(self.st,T)+dt*apply(self.mt,r)),new

    def energy(self,state):
        W,U,T=self.fields(state)
        def mean(f):
            e=(np.abs(f)**2)
            return .5*self.weight@(e[:,0]+2.*e[:,1:].sum(1))
        return mean(W)+mean(U),mean(T)

    def cells(self,state,nz=60,nx=180):
        # Analytic cell integrals in both coordinates. No interpolation
        # across the exterior/interior split after measurement.
        a=state[2]
        z=np.linspace(-1.,1.,nz+1)
        integ=C.chebvander(z,self.n)@C.chebint(self.cd)
        vertical=np.diff(integ,axis=0)*(.5*nz)
        freq=np.arange(self.m//2)/nx
        scale=np.sinc(freq)*np.exp(1j*np.pi*freq)
        modes=(vertical@a)*scale
        if nx<self.m:
            modes[:,1:]*=2.
            signal=(modes@np.exp(2j*np.pi*freq[:,None]*np.arange(nx))).real
        else:
            signal=irfft(modes,nx,axis=1,norm="forward")
        return signal+1.5-.25*(z[:-1]+z[1:])[:,None]


def simulate(file,ra,steps,dt=.01,size=REF):
    steps=sorted(set(int(t)for t in steps))
    assert steps[0]>=0
    with threadpool_limits(1):
        c=Channel(ra,dt,size)
        s=c.initialize(read(file))
        old=None
        frames={}
        stats=[]
        for i in range(steps[-1]+1):
            if i in steps:
                t=c.cells(s)
                kin,var=c.energy(s)
                assert np.isfinite(t).all() and 0.<kin<15 and 0.<var<3.
                frames[i]=t
                stats.append((i,float(t.min()),float(t.max()),float(kin),float(var)))
            if i!=steps[-1]:s,old=c.step(s,old)
        return frames,stats
