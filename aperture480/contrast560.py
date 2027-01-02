"""Exact contrast bounds for a finite union of linear nuisance models.

This module concerns a Euclidean deterministic noise ball. A local derivative
must be supplied by the caller. There is no unconditional noise calibration.
All quantities are double precision. The implementation uses compact SVD of
the projected object map and keeps unobservable directions explicit.
"""
from dataclasses import dataclass
import math
import numpy as np

def matrix(A):
    v=np.asarray(A,dtype=np.float64)
    if v.ndim!=2 or not np.isfinite(v).all():raise ValueError('finite matrix required')
    return v

def column_space(D,rtol=1e-10):
    u,s,_=np.linalg.svd(matrix(D),full_matrices=False)
    if not len(s):return u
    return u[:,s>rtol*s[0]]

def project_off(U,x):
    return x-U@(U.T@x)

@dataclass(frozen=True)
class Section:
    index:int
    residual:float
    sensitivity:float
    center:float
    radius:float
    @property
    def bounds(self):return (self.center-self.radius,self.center+self.radius)

class Elimination:
    def __init__(self,A,D,rtol=1e-10):
        self.A=matrix(A)
        self.D=matrix(D)
        assert self.A.shape[0]==self.D.shape[0]
        self.U=column_space(self.D,rtol)
        z=project_off(self.U,self.A)
        a,s,b=np.linalg.svd(z,full_matrices=False)
        keep=s>rtol*max(np.linalg.norm(self.A,2),np.finfo(float).tiny)
        self.L=a[:,keep]
        self.s=s[keep]
        self.R=b[keep]
        self.tol=rtol

    def witness(self,c):
        c=np.asarray(c,dtype=np.float64)
        if c.shape!=(self.A.shape[1],)or not np.isfinite(c).all():raise ValueError('bad contrast')
        h=self.R@c
        if np.linalg.norm(c-self.R.T@h)>self.tol*np.linalg.norm(c)*10:return None
        return self.L@(h/self.s)

    def cost(self,c):
        w=self.witness(c)
        if w is None:return math.inf
        return float(np.linalg.norm(w))

    def section(self,y,c,epsilon,index=0):
        v=np.asarray(y,dtype=np.float64)
        if v.shape!=(self.A.shape[0],)or not np.isfinite(v).all():raise ValueError('bad record')
        if not math.isfinite(epsilon) or epsilon<0:raise ValueError('bad radius')
        q=project_off(self.U,v)
        rem=project_off(self.L,q)
        r=float(np.linalg.norm(rem))
        tol=100*np.finfo(float).eps*max(np.linalg.norm(v),epsilon,1.)
        if r>epsilon+tol:return None
        w=self.witness(c)
        if w is None:return Section(index,r,math.inf,0.,math.inf)
        k=float(np.linalg.norm(w))
        return Section(index,r,k,float(w@q),math.sqrt(max(epsilon**2-r**2,0.))*k)

class Envelope:
    def __init__(self,A,spaces):
        self.A=matrix(A)
        self.spaces=[matrix(d)for d in spaces]
        if not len(self.spaces):raise ValueError('empty model')
        self.parts=[Elimination(self.A,d)for d in self.spaces]

    def field(self,y,c,epsilon):
        intervals=[]
        for i,m in enumerate(self.parts):
            a=m.section(y,c,epsilon,i)
            if a is not None:intervals.append(a)
        if not intervals:return None
        a=min(s.bounds[0]for s in intervals)
        b=max(s.bounds[1]for s in intervals)
        if math.isinf(a)or math.isinf(b):return None,math.inf,intervals
        return (a+b)*.5,(b-a)*.5,intervals

    def worst(self,c):
        costs={}
        for j,d in enumerate(self.spaces):
            for i,e in enumerate(self.spaces[:j+1]):
                costs[i,j]=Elimination(self.A,np.column_stack((d,e))).cost(c)
        return max(costs.values()),costs

def check():
    # Single branch, exact record-specific endpoints and infeasibility.
    e=np.eye(5)
    A=e[:,:2]
    B=e[:,2:3]
    m=Envelope(A,[B])
    c=np.array([1.,-2.])
    v=np.array([1.,2.,3.,.3,.4])
    assert m.field(v,c,.45)is None
    ctr,rad,_=m.field(v,c,.65)
    assert abs(ctr+3)<1e-12 and abs(rad-np.sqrt(5*(.65**2-.25)))<1e-12
    # A union can be observable at a record while worst-case risk is infinite.
    # Object direction at 45 degrees to two nuisance axes in a 2D plane.
    # Add third coordinate distinguishing the branches away from the plane.
    a=(e[:,0]+e[:,1])[:,None]
    d0=e[:,0:1]
    d1=e[:,1:3]
    u=Envelope(a,[d0,d1])
    assert math.isinf(u.worst([1.])[0])
    assert math.isinf(Elimination(a,np.column_stack((d0,d1))).cost([1.]))
    p=u.field(e[:,2],[1.],.1)
    assert len(p[2])==1 and abs(p[1]-.1)<1e-12
    # No blanket advantage from restricting the union to two spaces.
    rng=np.random.default_rng(560)
    for _ in range(30):
        A=rng.normal(size=(14,3))
        D=[rng.normal(size=(14,i))for i in (2,4)]
        pooled=np.column_stack(D)
        e=Envelope(A,D)
        c=rng.normal(size=3)
        top=e.worst(c)[0]
        both=Elimination(A,pooled)
        assert abs(top-both.cost(c))<1.e-9
        w=both.witness(c)
        assert np.linalg.norm(A.T@w-c)<1e-9 and np.linalg.norm(pooled.T@w)<1e-9
        # Construct the two global least-favorable explanations attaining
        # width 2*epsilon*top by choosing opposite residuals along the witness.
        eps=.12
        d=np.linalg.lstsq(np.column_stack((A,D[0],-D[1])),2*eps*w/top,rcond=None)[0]
        a=A@d[:3]+D[0]@d[3:5]
        b=D[1]@d[5:]
        assert abs(np.linalg.norm(a-b)-2*eps)<1e-9
        z,r,belong=e.field((a+b)*.5,c,eps)
        assert abs(r-eps*top)<1e-9 and len(belong)==2
        assert abs(c@d[:3]-2*eps*top)<1e-9
        # The envelope of a containing fallback is exactly the fallback.
        ex=Envelope(A,D+[pooled])
        obs=A@rng.normal(size=3)+D[0]@rng.normal(size=2)+.01*rng.normal(size=14)
        center,radius,f=e.field(obs,c,eps)
        allcenter,allradius,_=ex.field(obs,c,eps)
        one=both.section(obs,c,eps)
        assert abs(one.center-allcenter)<1e-8 and abs(one.radius-allradius)<1e-8
        assert abs(center-allcenter)+radius<=allradius+1e-8
        assert radius<=eps*top+1e-8
    # Three axes have pairwise spans strictly smaller than their joint span.
    H=np.eye(3)
    tri=Envelope(np.ones((3,1)),[H[:,k:k+1]for k in range(3)])
    assert abs(tri.worst([1.])[0]-1.)<1e-9
    assert math.isinf(Elimination(np.ones((3,1)),H).cost([1.]))
    print('contrast endpoints, worst-case pairs, fallback and incompatibility tests passed',flush=True)

if __name__=='__main__':check()
