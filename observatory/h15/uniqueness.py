"""Construct a linear wave ambiguity for any given measurement set.

This is a counterexample for a class of admissible solutions, not a lower
bound on a specific public generator. Pressure obeys the constant-speed
acoustic wave equation on a periodic 20 x 20 square. Each spatial coordinate
is averaged over its unit cell. The wave is a finite real sum of traveling
waves with zero time-average. No target observations are used.
"""
import json,sys
import numpy as np
from . import layout,pack,plans

def evaluate(plan,c=.21,kmax=7):
    pos=np.asarray(plan)
    if pos.shape[1]==3:pos=np.column_stack([pos,np.zeros(len(pos))])
    grid=np.arange(-kmax,kmax+1)
    k=np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
    k=k[(k!=0).any(1)]*(2*np.pi/20)
    n=np.linalg.norm(k,axis=1)
    phase=pos[:,:2]@k.T-c*pos[:,2,None]*n
    # Choose units with p_t + c div u = 0, u_t + c grad p = 0.
    vec=np.vstack([np.ones(len(k)),(k/n[:,None]).T])
    w=np.prod(np.sinc(k/(2*np.pi)),axis=1)*vec[pos[:,3].astype(int)]
    return np.column_stack([w*np.cos(phase),w*np.sin(phase)])/np.sqrt(len(k))

def project(A,tol=1.e-10):
    u,d,v=np.linalg.svd(A,full_matrices=False)
    r=int((d>tol*d[0]).sum())
    return np.eye(A.shape[1])-v[:r].T@v[:r],r

def construct(name,c=.21,kmax=7):
    plan=pack.layout(name)
    obs=evaluate(plan,c,kmax)
    targets=np.vstack([np.column_stack([layout.CENTER,np.full(16,t)]) for t in (1,2)])
    y=evaluate(targets,c,kmax)
    H=y[16:]-y[:16]
    P,rank=project(obs)
    u,s,v=np.linalg.svd(H@P,full_matrices=False)
    witness=P@v[0]
    witness/=np.linalg.norm(witness)
    leakage=abs(obs@witness).max()
    amplitude=np.sqrt(np.mean((H@witness)**2))
    if leakage>1.e-8 or amplitude<=.0001:raise ValueError((leakage,amplitude))
    out=dict(layout=name,rank=rank,dimension=P.shape[0],max_mismatch=float(2*leakage),
         min_max_rmse=float(amplitude),response_gap=float(2*amplitude),
         relative_null_energy=float(np.linalg.norm(H@P)**2/np.linalg.norm(H)**2),
         response_ambiguity_rank=int(np.linalg.matrix_rank(H@P,tol=1.e-9)))
    return out,witness,H,obs

def incremental(plan,c=.21,kmax=7):
    # Posterior trace reductions for a unit isotropic modal prior.
    _,_,H,A=construct(plan,c,kmax)
    q,r=project(A[:16])
    rem=H@q
    var=np.sum(rem*rem)
    series=[var]
    for row in A[16:]:
        d=q@row
        e=d@d
        if e>1.e-14:
            v=(H@d)**2/e
            q-=np.outer(d,d)/e
            var-=v.sum()
        series.append(var)
    return np.asarray(series)

if __name__=="__main__":
    for n in sys.argv[1:] or pack.LAYOUTS:
        out,w,H,A=construct(n)
        seq=incremental(n)
        assert abs(seq[-1]-out["relative_null_energy"]*np.sum(H*H))<1.e-6
        print(json.dumps(out))

def conduction(name,diffusivity=.00005,count=96):
    """Exact no-flow solutions of thermal Boussinesq equations.

    With vertical-only temperatures the buoyancy force is a vertical
    gradient absorbed into pressure. Flow at rest solves both no-slip
    and free-slip boundaries. The departure from the stationary conductive
    profile solves 1D Dirichlet diffusion on [0,2]. Compute exact cell means.
    The uncertain initial data are coefficients of vertical sine modes.
    """
    plan=pack.layout(name)
    t0=plan[:,2].min()
    def design(z):
        k=np.arange(1,count+1)[None,:]*np.pi/2
        h=.1
        t=z[:,2,None]-t0
        ab=z[:,1,None]
        vals=np.sin(k*(ab+.5)*h)*np.sinc(.5*k*h/np.pi)
        return vals*np.exp(-diffusivity*k*k*t)*(z[:,3,None]==0)
    A=design(plan)
    q=np.column_stack([layout.CENTER,np.ones(16),np.zeros(16)])
    B=design(q+[0,0,1,0])-design(q)
    P,rank=project(A,tol=1.e-13)
    u,s,v=np.linalg.svd(B@P,full_matrices=False)
    w=P@v[0]
    w/=np.linalg.norm(w)
    obs=A@w
    response=B@w
    amp=np.sqrt(np.mean(response**2))
    if abs(obs).max()>1.e-9 or amp<1.e-10:raise ValueError("unresolved numerical rank")
    return dict(layout=name,diffusivity=diffusivity,rank=rank,dimension=count,
        max_mismatch=float(2*abs(obs).max()),response_gap=float(2*amp),min_max_rmse=float(amp),
        relative_null_energy=float((s@s)/np.sum(B*B)),
        response_ambiguity_rank=int(np.linalg.matrix_rank(B@P,tol=1.e-9))),w,B,A
