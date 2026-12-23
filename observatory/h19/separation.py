"""Optimal *simultaneous* improvement over Hold on a vector-valued field.

Post-processing uses only a fixed synthetic experiment. Matrices and
directions do not enter any public predictor. Constructive upper and
lower bounds on optimal squared-error gain are checked outside the
conic solver. Every proposed action has a closed-form worst gain.
"""
import sys,json
from pathlib import Path
import numpy as np
from . import interval as I,uncertainty as U,geometry


def operators(family,name,dt):
    loc=I.queries()[0][:16]
    p=geometry.PLACES[name]
    x=np.column_stack([p,np.zeros(len(p),int)])
    rows=np.vstack([x,I.grid(loc,1),I.grid(loc,2)])
    result=[]
    for k in I.CASES[family]:
        y=I.uniqueness.evaluate(rows,k,7) if family=="acoustic"else I.thermal(rows,Ra=k,dt=dt)
        result.append((y[:len(x)],y[-16:]-y[-32:-16]))
    return result


def sections(laws,x):
    # Centers [n,law,16], conditional energy radii [n,law],
    # linear image of the unit ball [law,16,16].
    c=[];r=[];shapes=[]
    for A,H in laws:
        G,N,rank=I.coordinates(A)
        if rank!=len(A):raise ValueError("rank")
        b=x@G.T
        res=1.-(b*b).sum(1)
        if res.min()<-1.e-7 or abs(b@A.T-x).max()>1.e-8:
            raise ValueError("energy or history")
        c.append(b@H.T)
        r.append(res.clip(0.)**.5)
        # Thin SVD keeps the exact image of the ball, including its
        # off-diagonal correlations. Avoid eigendecomposing a squared
        # matrix when a spatial contrast has tiny singular value.
        u,s,_=np.linalg.svd(H@N,full_matrices=False)
        shapes.append(u*s)
    return np.stack(c,1),np.stack(r,1),np.stack(shapes)


def gains(a,c,r,F):
    """Any leading dimensions, then [query,component]. Units are MSE."""
    a=np.asarray(a,dtype=float)
    dot=np.einsum("...nd,nld->...nl",a,c)
    spread=np.linalg.norm(np.einsum("...nd,ldq->...nlq",a,F),axis=-1)*r
    return (2.*(dot-spread).min(-1)-(a*a).sum(-1))/a.shape[-1]


def project(c,r,F):
    """Nearest point to zero of the convex hull of ellipsoids.

    Variables are the physical prediction h and blocks of weights w_j
    and displacements q_j, with norm(q_j) <= w_j. Project each block
    back onto the feasible set after solving. Return a pair of bounds
    in field units, without trusting the reported solver residual.
    """
    import clarabel
    import scipy.sparse as sp
    n,d=c.shape
    q=F.shape[-1]
    scale=max(float(np.linalg.norm(c,axis=1).max()),float((r*np.linalg.norm(F,axis=(1,2))).max()),1.e-20)
    k=q+1
    C=np.column_stack([np.column_stack([c[i],F[i]*r[i]])for i in range(n)])/scale
    L=np.zeros((d+1+n*k,d+n*k))
    L[:d,:d]=np.eye(d)
    L[:d,d:]=-C
    L[d,d::k]=1.
    L[d+1:,d:]=-np.eye(n*k)
    b=np.zeros(len(L))
    b[d]=1.
    P=sp.diags(np.r_[np.ones(d),np.zeros(n*k)],format="csc")
    cones=[clarabel.ZeroConeT(d+1)]+[clarabel.SecondOrderConeT(k)for _ in range(n)]
    s=clarabel.DefaultSettings()
    s.verbose=False
    s.max_threads=1
    s.tol_gap_abs=1.e-11
    s.tol_gap_rel=1.e-10
    s.tol_feas=1.e-10
    raw=clarabel.DefaultSolver(P,np.zeros(d+n*k),sp.csc_matrix(L),b,cones,s).solve()
    if str(raw.status) not in ("Solved","AlmostSolved"):raise ValueError(raw.status)
    candidate=np.array(raw.x)[d:].reshape(n,k)
    w=candidate[:,0].clip(0.)
    w=w/w.sum()
    v=candidate[:,1:]
    v=v*np.minimum(1.,w/np.maximum(1.e-30,np.linalg.norm(v,axis=1)))[:,None]
    if not np.isfinite(w).all()or abs(w.sum()-1.)>1.e-12 or np.any(np.linalg.norm(v,axis=1)>w+1.e-12):
        raise ValueError("simplex")
    a=w@c+np.einsum("ldq,lq,l->d",F,v,r)
    score=float(gains(a[None],c[None],r[None],F)[0])
    # A negative support certificate cannot justify an active decision.
    # Keep zero as a competing feasible action with guaranteed gain zero.
    upper=float(a@a/d)
    if score>upper+1.e-13*scale**2:raise ValueError("dual bound")
    lower=max(score,0.)
    if score<=0:a=0.*a
    return a,lower,upper


def screening(c,r,F):
    axis=np.linalg.norm(F,axis=-1)
    lo=(c-r[:,:,None]*axis).min(1)
    hi=(c+r[:,:,None]*axis).max(1)
    coord=lo.clip(min=0.)+hi.clip(max=0.)
    if (gains(coord,c,r,F)<-1.e-11).any():raise ValueError("axis")
    return coord


def solve(laws,x):
    c,r,F=sections(laws,x)
    coord=screening(c,r,F)
    rank1=(c.mean(-1)-r*np.linalg.norm(F.mean(1),axis=-1)).min(1)
    alt=(c.mean(-1)+r*np.linalg.norm(F.mean(1),axis=-1)).max(1)
    constant=np.broadcast_to((rank1.clip(min=0.)+alt.clip(max=0.))[:,None],coord.shape)
    z=[project(m,d,F)for m,d in zip(c,r)]
    a,lb,ub=map(np.array,zip(*z))
    np.testing.assert_allclose(gains(a,c,r,F),lb,rtol=1.e-7,atol=5.e-14)
    if not np.isfinite(ub).all():raise ValueError("bound")
    other=gains(coord,c,r,F)
    scalar=gains(constant,c,r,F)
    # Scale by the largest unconditioned MSE feasible under a law.
    unit=max(np.linalg.norm(H,2)**2/H.shape[0] for _,H in laws)
    if max((other-ub).max(),(scalar-ub).max())>unit*1.e-8:
        raise ValueError("competitor exceeds upper bound")
    cut=unit*1.e-8
    active=lb>cut
    return dict(n=len(lb),unit=float(unit),tol=float(cut),
        strict=int(active.sum()),negligible=int((ub<=cut).sum()),
        unresolved=int(((lb<=cut)&(ub>cut)).sum()),
        coordinate=int((other>cut).sum()),mean_only=int((scalar>cut).sum()),
        joint_only=int((active&(other<=cut)).sum()),
        gain=float(lb.mean()),upper=float(ub.mean()),max_gap=float((ub-lb).max()/unit),
        coordinate_gain=float(other.mean()),constant_gain=float(scalar.mean()),
        profile=np.quantile(lb/unit,[.1,.5,.9]).tolist())


def examples():
    for plan in geometry.PLANS:
        for (kind,dt),x in zip(U.PANELS,np.split(U.histories()[plan],len(U.PANELS))):
            yield plan,kind,dt,x,operators(kind,plan,dt)


def main(dest):
    rows=[]
    for plan,kind,dt,x,laws in examples():
        row=solve(laws,x)
        rows.append(dict(layout=plan,kind=kind,dt=dt if kind=="thermal"else 1.,**row))
        print(plan,kind,dt,row["strict"],row["coordinate"],row["mean_only"],row["max_gap"],flush=True)
    dest.write_bytes((json.dumps(rows,indent=2,allow_nan=False)+"\n").encode())



def subset():
    from . import matrix as B
    fixed=("Flow.Free","Flow.Joint","Dual.Transfer","Dual.Free","Passage.Fixed","Symbol.Joint",
           "Scenarios.Joint","Shelter.Joint","Fiber.Joint","Ray.Joint","Caustic.Joint","FNO","SHRED")
    return tuple(dict.fromkeys(B.NOMINEES+tuple(k for k in fixed if k in B.MAIN)))


def collect(estimate):
    import torch
    # Physical coordinates in raw, weights in orthonormal DCT coordinates.
    return torch.stack([estimate[k]for k in ("raw","decision","soft","prob")],1).float()


def results(answers,methods):
    from . import matrix as B,assess
    expected=(len(methods),2,len(B.SEEDS),len(U.PANELS)*U.SIZE,4,16)
    if tuple(methods)!=subset()or answers.shape!=expected or not np.isfinite(answers).all():
        raise ValueError("wrong field inventory")
    reports=[]
    for j,(plan,kind,dt,x,laws)in enumerate(examples()):
        level=max(np.linalg.norm(H,2)**2/16 for _,H in laws)
        c,r,F=sections(laws,x)
        q=answers[:,j//len(U.PANELS),:,U.SIZE*(j%len(U.PANELS)):U.SIZE*(1+j%len(U.PANELS))]
        a,w,u,p=np.moveaxis(q.astype("f8"),-2,0)
        coeff=a@assess.U
        if p.min()<0. or p.max()>1. or u.min()<0. or u.max()>2.:raise ValueError("decision")
        for label,t in [("raw",a),("joint",(w*coeff)@assess.U.T),("graded",(u*coeff)@assess.U.T),
                        ("prob70",((p>=.7)*coeff)@assess.U.T)]:
            bound=gains(t,c,r,F)
            cost=np.mean(t*t,-1)
            dot=.5*(bound+cost)
            # Along this line the optimal nonnegative scaling maximizes
            # 2*scale*dot-scale^2*cost. Requires knowledge of the bank.
            ray=np.maximum(0.,dot)**2/np.maximum(1.e-36,cost)
            eps=level*1.e-8
            for i,method in enumerate(methods):
                for k,seed in enumerate(B.SEEDS):
                    margin=bound[i,k]
                    reports.append(dict(model=str(method),layout=plan,family=kind,
                         interval=dt if kind=="thermal"else 1.,seed=seed,action=label,
                         active=float((cost[i,k]>0.).mean()),
                         strict=int((margin>eps).sum()),harm_possible=int((margin< -eps).sum()),
                         improvable_along_ray=int((ray[i,k]>eps).sum()),
                         mean=float(margin.mean()),mean_scaled=float(margin.mean()/level),
                         ray_bound=float(ray[i,k].mean()),level=float(level)))
    return reports


def read_fields(root):
    from . import matrix as B
    from ..h15.ranges import read
    folder=root/"pred"/"main"
    def one(arm,name,seed):
        return read(folder/(B.key("both",name,seed,arm)+".npz"))["patch"]
    return np.array([[[one(arm,name,seed)for seed in B.SEEDS]for name in B.PLANS]for arm in subset()])


if __name__=="__main__":main(Path(sys.argv[1]))
