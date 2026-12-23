"""Analytic witness families and measurement decisions on the same geometry.

This is independent of the benchmark. Linear acoustics is exact. The
thermal system here is linear perturbation theory around conduction on a
stress-free plate with horizontal periodicity and uncertain material.
"""
import numpy as np
from pathlib import Path
import sys
from ..h15 import uniqueness,layout,pack
from ..h15.ranges import write

def waves(plan):
    return uniqueness.evaluate(plan,.21,7)

def thermal(plan,Ra=2450.,Pr=1.,dt=.01):
    # time in free-fall units for the thermal branch
    # Use the growing/slow branch in free-fall units. For the assumed
    # scales Ra and Pr are dimensionless. Positive mode m is vertical.
    pos=np.asarray(plan)
    k,m=np.meshgrid(np.arange(1,10),np.arange(1,8))
    k=k.flatten()*np.pi
    m=m.flatten()*np.pi
    d=k*k+m*m
    a=d*np.sqrt(Pr/Ra)
    b=d/np.sqrt(Pr*Ra)
    speed=np.sqrt(.25*(a-b)**2+k*k/d)
    lam=-.5*(a+b)+speed
    ph=(pos[:,0,None]+.5)*k/10.
    z=(pos[:,1,None]+.5)*m/20.
    # T=sin(mz), W=(lambda+b)*T satisfies both coupled equations
    # in the linearized Boussinesq system. Include theta and vertical w.
    scalar=np.sin(z)*np.sinc(k/(20*np.pi))*np.sinc(m/(40*np.pi))
    values=scalar*np.where(pos[:,3:4]==0,1.,lam+b)
    # Normalize basis by extrema on the common evaluation horizon.
    offset=np.where(lam<0,-24,2)
    weights=np.exp((pos[:,2,None]-offset)*dt*lam)
    return np.column_stack([values*np.cos(ph)*weights,values*np.sin(ph)*weights])/np.sqrt(len(k))

def candidates(plan,channels):
    used=set(map(tuple,plan))
    return np.array([(i,j,t,ch)for t in (0,-1,-2,-4,-8,-16,-24)
              for ch in channels for i in range(20)for j in range(20)
              if not(5<=i<15 and 5<=j<15)and (i,j,t,ch)not in used])

def choice(A,H,R,eta):
    P=np.eye(A.shape[1])-A.T@np.linalg.solve(A@A.T+eta**2*np.eye(len(A)),A)
    K=H@P
    den=np.maximum((R*(R@P)).sum(1)+eta**2,eta**2)
    improvement=np.square(R@K.T).sum(1)/den
    return improvement,np.trace(K@H.T)


def experiment(name,kind,eta=.003,dt=.01):
    plan=pack.layout(name)
    func=waves if kind=="wave"else lambda p:thermal(p,dt=dt)
    A=func(plan)
    targets=np.vstack([np.column_stack([layout.CENTER,np.full(16,t),np.zeros(16)])
                       for t in (1,2)])
    h=func(targets)
    H=h[16:]-h[:16]
    m=candidates(plan,(0,1,2)if kind=="wave"else(0,2))
    R=func(m)
    P,rank=uniqueness.project(A,tol=1.e-12)
    u,s,q=np.linalg.svd(H@P,full_matrices=False)
    e=P@q[0]
    e/=np.linalg.norm(e)
    err=float(abs(A@e).max())
    if err>1.e-9:raise ValueError("mismatch")
    scores,initial=choice(A,H,R,eta)
    z=np.abs(R@e)
    j=int(z.argmax())
    best=int(scores.argmax())
    amplitude=np.linalg.norm(H@e)/4
    # Direct check by augmenting the design at the chosen measurement.
    _,final=choice(np.vstack([A,R[best]]),H,R[:1],eta)
    np.testing.assert_allclose(initial-final,scores[best],rtol=1.e-6)
    def measurement(i):
        return dict(point=m[i].tolist(),gap=float(2*z[i]),fraction=float(scores[i]/initial))
    record=dict(family=kind,layout=name,sigma=eta,rank=rank,dt=dt if kind=="heat"else None,
          norm_columns=A.shape[1],candidates=len(m),max_disagreement=2*err,
          lower_bound=float(amplitude),collision_gap=float(2*amplitude),
          prior_variance=float(initial),remaining=float(final),
          median_fraction=float(np.median(scores)/initial),pair_max=measurement(j),
          design=measurement(best),ambiguity_rank=int((s>1.e-9).sum()))
    return record
if __name__=="__main__":
    runs=[experiment(n,"wave")for n in ("FourHybrid","Thermal1Now")]
    for dt in (.002,.005,.01,.025,.05,.1,.50):
        runs.extend(experiment(n,"heat",dt=dt)for n in ("FourHybrid","Thermal1Now"))
    write(Path(sys.argv[1]),runs)
