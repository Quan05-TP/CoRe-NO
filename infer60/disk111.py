"""Verify the delayed-moment response disk with independent linear solves."""
from pathlib import Path
import numpy as np,sys
from scipy.optimize import minimize_scalar
from .registry import table


def run(root):
    rng=np.random.default_rng(111042)
    C=lambda n:rng.normal(size=n)+1j*rng.normal(size=n)
    summary=[]
    for scale in (0.,1.e-5,.1,1.,1.e3):
        err=np.zeros(8)
        for k in range(96):
            r=scale*C(3)
            s=C(3)
            x,c,t=C(3)
            w=.01+rng.uniform(size=3)
            w=w/w.sum()
            mag=lambda v:np.vdot(v,w*v).real
            J=mag(r)
            h=np.vdot(r,w*s)
            L=10.**rng.uniform(-5.,2.)
            beta=h/(J+L)
            X=(np.column_stack((r,1j*r))*np.sqrt(w)[:,None])
            A=np.vstack((X.real,X.imag))
            B=np.r_[s.real,s.imag]*np.tile(np.sqrt(w),2)
            lin=np.linalg.lstsq(np.vstack((A,np.eye(2)*np.sqrt(L))),np.r_[B,0.,0.],rcond=None)[0]
            def record(i,delta,den=1.):
                assert np.isfinite(delta)
                err[i]=max(err[i],abs(delta)/den)
            record(0,beta-complex(*lin),1.+abs(beta))
            bound=(np.sqrt(J*mag(s-r*t))+L*abs(t))/(J+L)
            record(1,max(0.,abs(beta-t)-bound),1.+abs(t))
            if J==0:
                record(2,mag(s-r*t)-mag(s))
                continue
            a=h/J
            b2=mag(s-r*a)
            record(2,mag(s-r*t)-b2-J*abs(t-a)**2,1.+mag(s-r*t))
            opt=np.linalg.lstsq(A,B,rcond=None)[0]
            record(3,abs(a-complex(*opt)),1.+abs(a))
            slack=.01+rng.uniform()
            delta=b2+slack**2
            radius=abs(x)*slack/np.sqrt(J)
            center=a*x
            direction=np.exp(1j*rng.uniform(-np.pi,np.pi))
            for z in (direction,-direction):
                u=(center+z*radius)/x
                record(4,mag(s-r*u)-delta,1.+delta)
            v=center-c
            # A second calculation finds the worst gain on the circle
            # numerically, using angular coordinates in response space.
            rho=abs(v)
            d=max(rho-radius,0.)
            move=d*v/max(rho,1.e-60)
            def gain(angle):
                p=v+np.exp(1j*angle)*radius
                return abs(p)**2-abs(p-move)**2
            res=minimize_scalar(gain,bounds=(-np.pi,np.pi),
                    method='bounded',options=dict(xatol=1.e-12))
            assert res.success
            numerical=min(res.fun,gain(-np.pi),gain(np.pi))
            record(5,numerical-d**2,1.+rho*rho+radius*radius)
            # Independent support evaluation by the dual norm of A.
            vec=np.array([(np.conj(direction)*x).real,(np.conj(direction)*1j*x).real])
            u=np.linalg.lstsq(A.T,vec,rcond=None)[0]
            record(6,np.linalg.norm(u)*slack-radius,1.+radius)
            record(7,max(0.,2.*(np.conj(t)*v).real-2.*abs(t)*radius-abs(t)**2-d*d),
                     1.+rho*rho+radius*radius)
        assert max(err)<1.e-9,(scale,err)
        rec=dict(scale=scale,cases=96,**dict(zip(("ridge","bound","disk","center","edge","gain",
          "support","optimum"),err)))
        summary.append(rec)
        print("check",scale,max(err),flush=True)
    table(root/"geometry.csv",summary)
    print("end",flush=True)


if __name__=="__main__":
    dest,_=sys.argv[1:]
    run(Path(dest))
