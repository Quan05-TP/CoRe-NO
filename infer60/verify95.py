"""Set-valued recovery with a profiled unknown initial state.

Use the actual history and packet design matrices in small cases, including
a separate test of exact elimination in the local nonlinear inverse.
"""
from pathlib import Path
import sys,time,torch,numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar
from . import movie94 as m,state94 as reader,paired90 as p
from .registry import table,ar,save
from .design80 import ctr,rms

D=torch.double


def maxrel(x,y):
    return float(np.max(np.abs(x-y))/max(1.,np.max(np.abs(x)),np.max(np.abs(y))))


def ellipsoid(A,b,T,lam,cost):
    """Full target support of a ridge loss sublevel for one fixed law."""
    n=A.shape[1]
    P=A.T@A+np.eye(n)*lam
    B=np.linalg.cholesky(P)
    solve=lambda y:solve_triangular(B,y,lower=True)
    x=solve_triangular(B.T,solve(A.T@b),lower=False)
    value=np.sum((b-A@x)**2)+lam*(x@x)
    slack=cost-value
    X=solve(T.T).T
    W=X@X.T
    return value,T@x,W,slack,x,B


def test_support(index):
    # Many nuisance directions, some measurements repeated or constant.
    rng=np.random.default_rng(95009003+index)
    h,d,t=rng.integers(3,22),rng.integers(4,26),rng.integers(2,17)
    A=rng.standard_normal((h,d))
    b=rng.standard_normal(h)
    if index%5==0:A[:]=0.
    if index%4==0:A[0]=A[-1]
    if index%3==0:A[:,-1]=0.
    T=rng.standard_normal((t,d))
    if index%7==0:T[-1]=0.
    K=3
    v=rng.normal(size=t)
    v/=np.linalg.norm(v)
    expected=[]
    pts=[]
    reconstruction=[]
    directions=[]
    risks=[]
    sharp=[]
    nulls=[]
    for j in range(K):
        lam=(.015,.7,2.3)[j]
        x=A+(j>0)*rng.standard_normal((h,d))*.22
        z=T+(j>1)*rng.standard_normal((t,d))*.7
        C=np.vstack((x,lam**.5*np.eye(d)))
        y=np.r_[b,np.zeros(d)]
        u=np.linalg.lstsq(C,y,rcond=None)[0]
        cap=np.sum((C@u-y)**2)+rng.uniform(.016,2.)
        val,mean,W,slack,center,L=ellipsoid(x,b,z,lam,cap)
        shape=np.sqrt(slack*max(v@W@v,0.))
        a=np.array([v@mean-shape,v@mean+shape])
        expected.append(a)
        # Solve both constrained support problems with independent SVD.
        U,S,V=np.linalg.svd(C,full_matrices=False)
        direction=(V@z.T@v)/S
        r=V.T@((direction/max(1.e-16,np.linalg.norm(direction)))/S)
        shift=np.sqrt(cap-np.sum((C@u-y)**2))*r
        lo,hi=(v@z@(u+sign*shift)for sign in (-1,1))
        pts.append((lo,hi))
        reconstruction.append(maxrel(center,u))
        directions.append(maxrel(W,((z@V.T)/S)@((z@V.T)/S).T))
        risks.append(maxrel(a,np.array([lo,hi])))
        sharp.append(max(abs(np.sum((C@(u+s*shift)-y)**2)-cap)for s in (-1,1)))
        # Check a tangent chart where both the law and the state change.
        n=rng.integers(1,6)
        J=rng.standard_normal((h,n))
        Y=rng.standard_normal((t,n))
        if index%6==0:J[:]=0.
        if index%8==0:J[:,0]=x[:,0]
        if index%9==0:J[:,-1]=J[:,0]
        E=np.linalg.pinv(x,rcond=1.e-11)
        V0=np.eye(h)-x@E
        PJ=V0@J
        # Distinguish a joint null perturbation from all perturbations.
        def null(B):
            U,S,V=np.linalg.svd(B,full_matrices=True)
            return V[int((S>1.e-10*max(1.,S.max())).sum()):].T
        a=null(np.column_stack((x,J)))
        d0=null(x)
        b0=null(PJ)
        w=np.block([[d0,-E@J@b0],[np.zeros((n,d0.shape[1])),b0]])
        q=np.linalg.qr(w,mode="reduced")[0]
        Z=np.column_stack((z,Y))
        nulls.append(max(maxrel(q@q.T,a@a.T),maxrel(Z@q@q.T,Z@a@a.T)))
    U=np.min(expected),np.max(expected)
    exact=.5*(U[0]+U[1])
    objective=lambda u:max(abs(v-u)for row in pts for v in row)
    support=minimize_scalar(objective,method="bounded",bounds=(U[0]-1.,U[1]+1.),
                            options={"xatol":1.e-12})
    assert abs(objective(exact)-(U[1]-U[0])*.5)<2.e-8
    assert abs(exact-support.x)<2.e-6
    row=dict(draw=index,state=max(reconstruction),map=max(directions),extrema=max(risks),
             boundary=max(sharp),tangent=max(nulls),center=abs(exact-support.x))
    assert max(row[k]for k in ("state","map","extrema","boundary","tangent"))<2.e-8,row
    return row


def verify_matrix(g):
    h,q,y,info=p.build("verify",g,"Disperse","TwinState",2)
    h=torch.tensor(h).flatten(0,1)
    q=torch.tensor(q).repeat_interleave(2,0)[:,None]
    h=torch.cat((h,h[-1:]*0.),0)
    q=torch.cat((q,q[-1:]*0.),0)
    x=torch.cat([q,q*-3.,q],1)
    lib=m.basis(g,h.device,160.)
    item=lib.train(h,modes=72,steps=2,floor=.004)
    change=h.clone()
    change[:,lib.hold]+=torch.linspace(-1.,3.,int(lib.hold.sum()))[None]
    other=lib.train(change,modes=72,steps=2,floor=.004)
    for k in ("fit","indices","scale","atom","theta","rate","mean","amplitude"):
        assert torch.equal(item[k],other[k]),k
    ip=lib.choose(item)
    z,r=lib.predict(ip,x,refine=0)
    u,t=lib.predict(ip,q,refine=0)
    alone=(u[:,0]-z[:,0]).abs().max().item()
    assert torch.equal(z[:,0],z[:,2])or torch.allclose(z[:,0],z[:,2],atol=1.e-12)
    assert alone<1.e-10
    # A second calculation omits the Woodbury identity entirely. It
    # constructs and solves the full regularized least squares problem.
    theta=ip["rate"]
    phi=lib.profile(ip,theta)
    H,channels=lib.design(ip,theta,False)
    X=m.xy(H[:,0])
    mean=X.mean(1,True)
    X=X-mean
    target=ctr(ip["data"])
    _,Q,T=lib.track(ip,theta)
    pos=r[:,0,6]
    shift=torch.exp(pos[:,None]*phi[:,0])
    measurement=m.xy(Q*shift[:,None,:])-mean
    destination=m.xy(T*shift[:,None,:])
    obs=(q[:,0].double()-ip["mean"][:,None])/ip["amplitude"][:,None]-ip["data"].mean(-1,True)
    mu,risk=[],[]
    for j in range(len(h)):
        A=np.vstack((X[j].numpy(),measurement[j].numpy()))
        b=np.r_[target[j].numpy(),obs[j].numpy()]
        T0=destination[j].numpy()
        lam=float(ip["regularizer"][j,0])
        value,pred,C,_,c,L=ellipsoid(A,b,T0,lam,1.e15)
        amp=ip["amplitude"][j].item()
        scale=rms(ctr(m.gen.packet(q[j:j+1],g)[1])).item()
        pred-=np.mean(pred)
        size=max(1.e-30,np.mean(pred**2)**.5)
        gain=min(1.,2.5*scale/(size*amp))
        mu.append(pred*amp*gain)
        risk.append(np.sqrt(lam*np.trace(C)/16.)*amp/scale)
    a=maxrel(z[:,0,0].numpy(),np.array(mu))
    b=maxrel(r[:,0,19].numpy(),np.array(risk))
    assert max(a,b)<5.e-7,(a,b)
    return dict(gap=g,hold=int(lib.hold.sum()),interference=alone,woodbury=a,uncertainty=b)


if __name__=="__main__":
    root=Path(sys.argv[1])
    torch.set_num_threads(3)
    z=[test_support(i)for i in range(512)]
    table(root/"support.csv",z)
    print("maxima",len(z),{k:max(v[k]for v in z)for k in z[0]},flush=True)
    rows=[verify_matrix(g)for g in (14,4)]
    table(root/"check.csv",rows)
    print("verified",rows,flush=True)
