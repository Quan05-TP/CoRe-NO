"""Exact uncertainty intervals under *sets* of unknown propagation laws.

Condition on a nonzero, identical observation history rather than only
constructing opposite solutions in the null space of one operator.
This finite family is independent of the public benchmark. Computation
uses double precision. All figures refer to the stated modal energy ball.
"""
import sys,json
from pathlib import Path
import numpy as np
from ..h15 import uniqueness
from ..h18.observability import thermal
from . import geometry

EPS=1.e-11
CASES={"acoustic":(.45,.66,.84,.98),"thermal":(1800.,2450.,6200.,11000.)}
HISTORY=("pilot","Twelve","Thermal1Now")
LIMIT=1.


def grid(plan,t):
    return np.column_stack((plan,np.full(len(plan),t,dtype=int),np.zeros(len(plan),int)))


def queries():
    # Receiver groups intersect the same central row at increasing depths.
    bands=[]
    for d in range(1,6):
        bands.append([(i,4+d)for i in range(8,12)])
    center=[(i,j)for i in range(8,12) for j in range(8,12)]
    points=center+sum(bands,[])
    B=np.zeros((3+len(bands),len(points)))
    B[0,:16]=.25
    B[1,:16]=np.tile([1.,1.,-1.,-1.],4)*.25
    B[2,:16]=np.tile([1.,-1.,1.,-1.],4)*.25
    for i in range(len(bands)):
        B[i+3,16+4*i:20+4*i]=.5
    return points,B


def matrices(kind,plan,dt=.02):
    loc,W=queries()
    x=geometry.PLACES["Twelve"][:16]if plan=="pilot"else geometry.PLACES[plan]
    x=np.column_stack((x,np.zeros(len(x),int)))
    xy=np.vstack((x,grid(loc,1),grid(loc,2)))
    result=[]
    for param in CASES[kind]:
        y=(uniqueness.evaluate(xy,param,7)if kind=="acoustic"else
           thermal(xy,Ra=param,dt=dt))
        a,b,c=np.split(y,[len(x),len(x)+len(loc)])
        result.append((a,W@(c-b)))
    return result


def coordinates(A,tol=EPS):
    u,v,h=np.linalg.svd(A,full_matrices=False)
    keep=v>tol*v[0]
    return ((h[keep].T/v[keep])@u[:,keep].T,
            np.eye(A.shape[1])-h[keep].T@h[keep],int(keep.sum()))


def shared_observations(bank,n=256,seed=149):
    # Vary the relative norm of the minimal explanations. Retain only
    # directions resolved in every observation range. Smallest jointly
    # explainable scales can be negligible in this exact test.
    # All in-scope examples have full row rank. Fail instead of
    # creating near-collisions with a truncated pseudoinverse.
    for A,_ in bank:
        if coordinates(A)[2]!=len(A):raise ValueError("rank deficient")
    U=np.eye(len(bank[0][0]))
    # Whiten the stack of inverse solutions via SVD to avoid squaring
    # the condition number. The draw has no access to output kernels H.
    Q=np.vstack([coordinates(A)[0]@U for A,H in bank])
    _,sigma,rot=np.linalg.svd(Q,full_matrices=False)
    keep=sigma>1.e-13*sigma[0]
    base=U@(rot[keep].T/sigma[keep])
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,base.shape[1]))@base.T
    energy=np.stack([np.linalg.norm(x@coordinates(A)[0].T,axis=1) for A,H in bank])
    radius=rng.uniform(.2,.99,n)
    return x*(radius/energy.max(0))[:,None],base.shape[1]

def intervals(A,H,x,limit=LIMIT):
    C,P,r=coordinates(A)
    b=x@C.T
    a=np.linalg.norm(b,axis=1)
    f=np.maximum(0.,limit*limit-a*a)**.5
    if (a>limit+1.e-7).any():raise ValueError("infeasible inputs")
    null=H@P
    norms=np.linalg.norm(null,axis=1)
    shift=b@H.T
    width=f[:,None]*norms
    u=null/np.maximum(norms[:,None],1.e-18)
    # Check actual witnesses x -> b plus/minus a worst perturbation along
    # each target coordinate, including the nonzero observed background.
    sample=b[:,None,None,:]+np.array([-1.,1.])[None,None,:,None]*u[None,:,None,:]*f[:,None,None,None]
    mismatch=np.abs(sample@A.T-x[:,None,None,:]).max()
    achieved=(sample*H[None,:,None,:]).sum(-1)
    err=max(np.abs(achieved-np.stack([shift-width,shift+width],-1)).max(),
            np.maximum(np.linalg.norm(sample,axis=-1)-limit,0.).max())
    return shift,width,r,max(float(mismatch),float(err),float(abs(b@A.T-x).max()))


def envelope(shift,width):
    lo=(shift-width).min(0)
    hi=(shift+width).max(0)
    radius=.5*(hi-lo)
    guess=.5*(hi+lo)
    # Under scalar absolute risk, the maximum error equals the half range
    # plus distance to the robust center for any guess.
    worst=width.max(0)
    return guess,radius,worst


def audit(bank,x):
    dim=x.shape[1]
    data=[intervals(A,H,x)for A,H in bank]
    mu,w,r,errs=zip(*data)
    if max(errs)>1.e-8:raise ValueError(("witness tolerance",max(errs)))
    shift,width=np.stack(mu),np.stack(w)
    mid,radius,within=envelope(shift,width)
    spec=shift[1]
    exceeds=abs(spec-mid)
    def quant(a):
        return np.quantile(a,[.1,.5,.9],axis=0).tolist()
    report=dict(rank=list(r),dim=int(dim),error=max(errs),n=len(x),
        exterior_rms=quant(np.sqrt((x*x).mean(1))),
        covers_zero=((abs(mid)<=radius).mean(0)).tolist(),
        joint_radius=quant(radius),largest_fixed=quant(within),
        extra=quant(radius-within),extra_share=quant((radius-within)/np.maximum(radius,1.e-18)),
        assumed_second_excess=quant(exceeds),
        sign_identified=(abs(mid)>radius).mean(0).tolist(),
        sign_given_second=(abs(shift[1])>width[1]).mean(0).tolist(),
        law_increases_radius=((radius-within)>1.e-9*radius).mean(0).tolist(),
        robust_nonzero_gain=(np.maximum(0.,abs(mid)-radius)).mean(0).tolist(),
        witness_lower=(shift-width).min(0)[0].tolist(),
        witness_upper=(shift+width).max(0)[0].tolist())

    return report,mid,radius

def nested(kind,plan,rows=256,seed=149,dt=.02):
    bank=matrices(kind,plan,dt)
    x,dim=shared_observations(bank,rows,seed)
    if not (np.linalg.norm(x,axis=1)>0).all():raise ValueError("empty input")
    post,m,r=audit(bank,x)
    before,a,b=audit([(A[:16],H)for A,H in bank],x[:,:16])
    drift=abs(m-a)+r-b
    if np.max(drift)>1.e-8:raise ValueError("interval not nested")
    return dict(kind=kind,plan=plan,dt=dt if kind=="thermal"else None,
        pilot=before,full=post,max_nesting_defect=float(np.maximum(drift,0.).max()),
        median_reduction=np.median(1.-r/b,axis=0).tolist(),
        sign_resolved=((abs(m)>r)&(abs(a)<=b)).mean(0).tolist())

def run(target):
    data={}
    for kind in CASES:
        for plan in HISTORY[1:]:
            for dt in ((.02,.0125)if kind=="thermal"else(.02,)):
                v=nested(kind,plan,dt=dt)
                h=v["full"]
                name=kind+"/"+plan+("/"+str(dt)if kind=="thermal"else"")
                data[name]=v
                print(name,h["error"],np.round(v["median_reduction"],3),
                    np.round(v["sign_resolved"],3),np.round(h["law_increases_radius"],3))
    target.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":run(Path(sys.argv[1]))
