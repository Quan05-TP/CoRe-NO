"""Post hoc convex feasibility, never a deployable solver or a training target.

The oracle sees the answer only after the prediction and scoring commitments.
Certify a bracket from feasible primal and dual points regardless of convergence.
"""
from itertools import combinations
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from . import book70 as b,readout70 as rd,reduce70 as r
from .book70 import ar,READERS,SLOTS,table,TICKS
from .report import read
from .report68 import average
from .report69 import archive

KEY="531e3bdd520a0adb042d08e439c961eefaf7fd625a0818ef4a69bd165ca6f684"
RUN="capacity70a"
ROOT="frontier70a"


def dot(a,b):return (a*b).mean(-1)


def bracket(v,y):
    """Enumerate all affine faces. Projection onto the simplex is unnecessary.

    Clip negative coefficients to get an upper bound. For the lower bound
    any vector in the dual unit ball will do, even in degenerate cases.
    """
    n,k,d=v.shape
    assert d==16 and k<=7 and y.shape==(n,d) and v.dtype==torch.double
    t=v-y[:,None]
    unit=t.abs().amax((1,2),True).clamp_min(1.e-100)
    t=t/unit
    i=torch.arange(n,device=y.device)
    best=dot(t,t).argmin(-1)
    gap=t[i,best]
    for h in range(2,k+1):
        combos=torch.tensor(list(combinations(range(k),h)),device=v.device)
        face=t[:,combos]
        # Pick the smallest residual as the base point for each face.
        j=dot(face,face).argmin(-1)
        ix=(torch.arange(h,device=y.device)+j[...,None])%h
        z=face.gather(2,ix[...,None].expand(-1,-1,-1,16))
        origin=z[:,:,:1]
        delta=z[:,:,1:]-origin
        scale=delta.norm(dim=-1,keepdim=True).clamp_min(1.e-100)
        A=delta/scale
        gram=A@A.transpose(-1,-2)
        eye=torch.eye(h-1,device=v.device,dtype=v.dtype)
        # Column scaling and a ridge stabilize repeated and zero vertices.
        rhs=A@origin.transpose(-1,-2)
        coeff=-torch.linalg.solve(gram+1.e-12*eye,rhs)/scale
        w=torch.cat((1.-coeff.sum(2,True),coeff),2).clamp_min(0.)
        w=w/w.sum(2,True)
        res=(w*z).sum(2)
        trial=res[i,dot(res,res).argmin(-1)]
        gap=torch.where((dot(trial,trial)<dot(gap,gap))[:,None],trial,gap)
    norm=r.norm(gap)
    direction=gap/norm[:,None].clamp_min(1.e-90)
    bottom=dot(t,direction[:,None]).amin(-1).clamp_min(0.)
    factor=unit[:,0,0]
    assert (bottom<=norm+2.e-12).all()
    return bottom*factor,norm*factor


def check():
    n=48
    gen=torch.Generator().manual_seed(5701)
    y=torch.randn(n,16,dtype=torch.double,generator=gen)
    zero=torch.zeros_like(y)
    for scale in (0.,1.,1.e-35,1.e14):
        x=y*scale
        a=torch.stack((zero,x,x,-x,-x),1)
        lo,hi=bracket(a,x*.73)
        assert (hi<=r.norm(x)*1.e-9).all()
        lo,hi=bracket(a,2.*x)
        torch.testing.assert_close(lo,r.norm(x),atol=1.e-75,rtol=1.e-9)
        torch.testing.assert_close(hi,r.norm(x),atol=1.e-75,rtol=1.e-9)
    v=torch.randn(n,7,16,dtype=torch.double,generator=gen)
    v[:,2]=v[:,1]
    v[:,3]=0.
    lo,hi=bracket(v,y)
    assert (hi-lo).max()<1.e-8 and (hi<=r.norm(y)+1.e-12).all()
    # Independent constrained solution for generic and repeated columns.
    from scipy.optimize import minimize
    for a,b0,l,u in zip(v.numpy(),y.numpy(),lo.numpy(),hi.numpy()):
        q=minimize(lambda w:np.mean((w@a-b0)**2),np.full(7,1./7),method="SLSQP",
              bounds=[(0.,1.)]*7,constraints=dict(type="eq",fun=lambda w:w.sum()-1.),
              options=dict(ftol=1.e-13,maxiter=256))
        assert q.success and l-1.e-7<=np.sqrt(q.fun)<=u+1.e-7
    print("capacity checks passed",n,flush=True)


def capture(home,proof,order,reg,prior,i,t,p,g):
    z=b.load(home,order,i,t,p,g)
    chosen=z["choice"][:,0]
    current,info=rd.assemble(home,i,t,p,g,proof,reg,prior)
    q=torch.as_tensor(current[np.arange(len(chosen)),chosen],device="cuda")
    w=torch.as_tensor(info[np.arange(len(chosen)),chosen,4:9],device="cuda")
    del current,info
    true=torch.as_tensor(r.truth(home,reg,p,g),device="cuda")
    pilot,x,y=b.pilots(home,reg,p,g,"cuda")
    payload=b.paid(home,reg,p,g,pilot)
    # Reproduce the exact f32 normalization and inverse for the AKR vertex.
    kernel=[]
    for a in range(6):
        values=torch.cat((x[:,:,a],payload[:,:,a]),1)
        u=b.ex.features(values,g,a)[0]
        k=b.ex.krige(values,g,a)
        kernel.append(((k/u)*u)[:,32:].flatten(0,1))
    ker=torch.stack(kernel,1)[torch.arange(len(chosen),device="cuda"),
                   torch.as_tensor(chosen,device="cuda",dtype=torch.long)].double()
    def col(k):return q[:,READERS.index(k)]
    base=col("NumMeanShell")
    zero=col("OldZero")
    bank=torch.stack([base,zero,ker,col("CrossIncrement"),col("CrossPhase"),
                      col("OldSelfScale"),col("OldRecenter")],1)
    fit=col("Tangent")
    dev=r.norm((bank[:,:5]*w[...,None]).sum(1)-fit).sum()/r.norm(true).sum()
    assert dev<1.e-4,dev
    return true,fit,bank,dev

def losses(y,fit,bank,meta,dev):
    out=[]
    for label,op in (("center",r.center),("full",lambda z:z)):
        goal=op(y)
        space=op(bank)
        mass=r.norm(goal).sum()
        def ratio(z):return float(z.sum()/mass)
        def measure(z):return ratio(r.norm(z-goal))
        row=dict(meta,criterion=label,n=len(y),reconstruction=float(dev),
              current=measure(op(fit)),base=measure(space[:,0]),
              selfscale=measure(space[:,5]),recenter=measure(space[:,6]),
              best_vertex=ratio(r.norm(space[:,:5]-goal[:,None]).amin(1)))
        for k in (3,5,7):
            lower,upper=bracket(space[:,:k],goal)
            row["lower"+str(k)]=ratio(lower)
            row["upper"+str(k)]=ratio(upper)
            if k>3:assert row["upper"+str(k)]<=row["upper"+str(k-2)]+1.e-8
        assert row["upper5"]<=row["best_vertex"]+1.e-8
        assert row["lower5"]<=row["current"]+1.e-4
        assert all(np.isfinite(a)for a in row.values()if not isinstance(a,str))
        out.append(row)
    return out


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    assert ar.get(home/b.REPORT/"proof.json")["predictions"]==KEY
    proof=b.registered(home,KEY,b.FORECAST)
    order=b.registered(home,proof["parent"],b.PURCHASE)
    reg=b.identities(home)
    prior=b.past.sealed(home,b.OLD)
    rows=[]
    for p,g in b.PLANS:
        for t in TICKS:
            y,fit,v,dev=capture(home,proof,order,reg,prior,i,t,p,g)
            row=losses(y,fit,v,dict(panel=p,gap=g,clock=t,slot=i),dev)
            rows.extend(row)
            print("complete",i,p,g,t,round(row[0]["upper5"],6),row[0]["reconstruction"],flush=True)
    path=home/RUN/(str(i)+".csv")
    table(path,rows)
    ar.put(path.with_suffix(".json"),dict(slot=i,key=KEY,sha=ar.stamp(path)))
    print("end",i,flush=True)


def collect(home):
    rows=[]
    proof={}
    for i in SLOTS:
        path=home/RUN/(str(i)+".csv")
        doc=ar.get(path.with_suffix(".json"))
        assert doc["slot"]==i and doc["key"]==KEY
        proof[i]=doc["sha"]
        rows.extend(read(path,doc["sha"]))
    groups=list(average(rows,("panel","gap","clock","criterion")))
    assert len(rows)==512 and len(groups)==64
    maximum=max(float(row[f"upper{k}"])-float(row[f"lower{k}"])for row in rows for k in (3,5,7))
    f=home/ROOT
    f.mkdir(exist_ok=True,parents=True)
    table(f/"all.csv",rows)
    table(f/"mean.csv",groups)
    ar.put(f/"proof.json",dict(input=KEY,read=proof,max_width=maximum,post_hoc=True))
    print("max width",maximum)
    archive(home,f,["all.csv","mean.csv","proof.json"],"capacity70_")


if __name__=="__main__":
    if len(sys.argv)==1:check()
    elif sys.argv[1]=="collect":collect(Path(sys.argv[2]))
    else:
        stage,slot,folder=sys.argv[1:]
        assert stage==RUN and int(slot)in SLOTS
        run(Path(folder),int(slot))
