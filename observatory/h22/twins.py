"""Exact ambiguity of a finite propagator, audited by independent forward solves.

Both worlds have the SAME initial field and material outside the blind
square. Their interior material perturbations differ. The two observation
vectors must agree even on the union of every acquisition layout.
"""
import json,sys,time
from pathlib import Path
import numpy as np
from . import bank as B,crosswave as C
from scipy.optimize import linprog
from scipy.linalg import svd

def kernel(a,rtol=None):
    u,s,v=svd(a,full_matrices=True,lapack_driver="gesvd")
    if rtol is None:rtol=max(a.shape)*np.finfo(a.dtype).eps
    rank=int(np.sum(s>s[0]*rtol))
    return v[rank:].T

def normalize(x):
    r=np.sqrt((x*x).mean())
    if r<1.e-14:raise ValueError("zero")
    return x/r

def witness(a,b,opposite=True):
    # Find a unit coefficient sharing every measurement, with largest
    # difference at the hidden target. Optionally make the two responses
    # exactly opposite. No restrictions on initial sign in this function.
    A=a[:,:124]-b[:,:124]
    H=a[:,124:]-b[:,124:]
    E=a[:,124:]+b[:,124:]
    L=np.column_stack((A,E))if opposite else A
    v=kernel(L.T)
    if not v.shape[1]:raise ValueError("no kernel")
    h=H.T@v
    _,s,u=svd(h,full_matrices=False)
    w=v@u[0]
    return w,dict(dimension=v.shape[1],gain=float(s[0]),
              residual=float(np.max(np.abs(w@L))),exterior=float(B.rms(w@a[:,:124])))

def rates(a,b):
    i,j=a[:124],b[:124]
    u,v=a[124:],b[124:]
    s=float(B.rms((i+j)*.5))
    y=float(.5*(B.rms(u)+B.rms(v)))
    dist=float(B.rms((u-v)*.5))
    delta=np.abs(i-j)*.5
    return dict(signal=s,pilot=float(B.rms(.5*(i[:16]+j[:16]))),
         center=y,lower=dist,relative=dist/max(s,1.e-25),
         hold=dist/max(y,1.e-25),noise=float(delta.max()/max(s,1.e-25)),
         rms_noise=float(B.rms(delta)/max(s,1.e-25)),
         signed_mean_gap=float(.5*abs(np.mean(u-v))),
         corr=float(np.mean(u*v)/max(1.e-24,B.rms(u)*B.rms(v))))

def positive(a,b):
    # Allow tiny absolute observation error. Enforce a nonnegative source
    # on this grid by using a convex combination of Gaussian sources.
    A=(a[:,:124]-b[:,:124]).T
    Y=a[:,124:]-b[:,124:]
    c=Y.mean(1)
    # Linear optimization of the difference of spatial averages.
    n=len(a)
    eq=np.ones((1,n))
    eps=2.e-6
    best=None
    for sign in (-1.,1.):
        t=linprog(sign*c,A_ub=np.vstack((A,-A)),b_ub=np.full(2*len(A),eps),
                  A_eq=eq,b_eq=[1.],bounds=(0.,None),method="highs",
                  options={"primal_feasibility_tolerance":1.e-9,"dual_feasibility_tolerance":1.e-9,
                           "threads":1})
        if t.success and (best is None or t.fun<best.fun):best=t
    if best is None:return None
    return np.maximum(0.,best.x)

def material(seed,layer,n):
    rng=np.random.default_rng(seed)
    t=(np.arange(n)+.5)/n
    z=C.medium(rng,t,layer)
    x,y=np.meshgrid(t-.5,t-.5,indexing="ij")
    bump=np.where(np.maximum(abs(x),abs(y))<.25,
                  np.cos(2*np.pi*x)**2*np.cos(2*np.pi*y)**2,0.)
    a=z*(1.+.28*bump)
    b=z*(1.-.28*bump)
    return a,b

def centres(size):
    x=np.linspace(.122,.878,size)
    i,j=np.meshgrid(x,x,indexing="ij")
    return np.stack((i.ravel(),j.ravel()),1)

def shapes(n,pos,width=.042):
    t=(np.arange(n)+.5)/n
    f=np.exp(-.5*((t[None,:,None]-pos[:,None,:])/width)**2)
    u=f[:,:,0,None]*f[:,None,:,1]
    return u

def propagate(field,speed,cut,refine):
    # Independent numerical replay using the actual full field.
    f=C.pressure(field,speed,cut,refine)
    x,d=C.project(f[None])
    return x[0].astype(float),d[0].astype(float)

def forward(table,nf,dt):
    u,w=table
    return np.stack([propagate(a,w,nf,dt)[0]for a in u])

def solve(seed,layer,n=80,size=14,refine=2):
    pos=centres(size)
    label="strata"if layer else "bumps"
    a,b=material(seed,layer,n)
    table=shapes(n,pos)
    cut=18 if layer else 13
    first,second=[forward((table,w),cut,refine)for w in (a,b)]
    experiments={}
    weights={}
    for method in ("opposite","maximum","positive"):
        if method=="positive":
            w=positive(first,second)
            if w is None:
                experiments[method]=dict(status="infeasible")
                continue
            diagnostics={}
        else:
            w,diagnostics=witness(first,second,method=="opposite")
        # A common source rescales both media by the same constant.
        weights[method]=w
        core=w@table.reshape(len(w),-1)
        sizes=float(B.rms(core))
        result=dict(contrast=rates(w@first/sizes,w@second/sizes),diagnostics=diagnostics,
                    nonzero=int((abs(w)>1.e-8).sum()),minimum=float(core.min()/sizes),
                    maximum=float(core.max()/sizes))
        for scale in (1,2,4):
            x0,x1=[propagate((core/sizes).reshape(n,n),z,cut,refine*scale)[0]for z in (a,b)]
            result["replay"+str(scale)]=rates(x0,x1)
        experiments[method]=result
    return dict(seed=seed,kind=label,n=n,size=size,refine=refine,experiments=experiments),weights

def run(dest,count=6,n=80,size=14,refine=2):
    start=time.perf_counter()
    out=[]
    for j in range(count):
        for layer in (True,False):
            a,w=solve(541787+97*j,layer,n,size,refine)
            out.append(a)
            for k,v in a["experiments"].items():
                if "contrast"not in v:print(k,"infeasible",flush=True);continue
                print(j,a["kind"],k,*(round(v[name]["noise"]*100,5) for name in
                    ("contrast","replay1","replay2","replay4")),
                    "rel",round(v["replay4"]["relative"],4),"hold",round(v["replay4"]["hold"],4),
                    "s",round(time.perf_counter()-start,2),flush=True)
    with dest.open("x",encoding="utf-8")as f:json.dump(out,f,allow_nan=False,indent=1)

if __name__=="__main__":run(Path(sys.argv[1]),*map(int,sys.argv[2:]))
