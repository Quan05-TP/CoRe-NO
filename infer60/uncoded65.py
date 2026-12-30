"""Recover advection from an unknown quadratic tracer and test address mismatch."""
from pathlib import Path
import sys,io,zipfile
import numpy as np
from reach53.aperture import NAMES,N,CORE,design,PRICE,COMMON
from reach53 import archive as ar
from .registry import table
from .identities65 import enumerate_cases,VELOCITIES,center,norm,GAPS
from .coverage65 import shared,columns

PROBE="tracer65a"
STRATA=(("exact",0.,0.),("small",.001,0.),("noisy",.01,0.),("misspecified",.01,.02))
METHODS=("Restricted","Fixed","Adaptive","Permuted","KnownPlan")
SCALE=18.


def features(x):
    a,b,t=np.moveaxis(x,-1,0)
    a=(a+.5)/SCALE
    b=(b+.5)/SCALE
    return np.stack((1.+0.*a,a,b,t,a*a*.5,a*b,b*b*.5,a*t,b*t,t*t*.5),-1)


def speed(layout,values):
    assert values.ndim==2 and values.shape[1]==COMMON
    mat=features(layout[0,:COMMON])
    coef=values@np.linalg.pinv(mat).T
    # Scale mixed derivatives back to integer coordinates. Project into
    # the known finite velocity set. Never look up a simulation identity.
    H=np.stack([coef[:,[4,5]],coef[:,[5,6]]],1)
    delta=-SCALE*coef[:,7:9]
    if np.linalg.matrix_rank(mat)==10:
        u=np.einsum("bij,bj->bi",np.linalg.pinv(H),delta)
        estimate=np.rint(u).clip(-10,10).astype(int)
        zero=(estimate==0).all(1)
        if zero.any():
            axis=abs(u[zero]).argmax(1)
            jj=np.flatnonzero(zero)
            estimate[jj,axis]=np.where(u[jj,axis]<0,-1,1)
    else:
        # If the pilot locations lie on one circle, the spatial trace
        # interferes with the intercept. Use the conditional design matrix.
        err=[]
        for v in VELOCITIES:
            z=layout[0,:COMMON].copy()
            z[:,:2]-=z[:,2:]*v
            basis=features(z)[:,[0,1,2,4,5,6]]
            err.append(np.linalg.norm(values-(values@np.linalg.pinv(basis).T)@basis.T,axis=1))
        estimate=np.asarray(VELOCITIES)[np.argmin(np.stack(err,1),1)]
    return estimate


def finish(pilot,paid,template):
    seed=[tuple(row)for row in pilot]
    extra=[tuple(row)for row in paid]
    entries=seed+extra
    assert len(set(entries))==len(entries) and len(extra)<=PRICE
    for row in template:
        if len(entries)==75:break
        t=tuple(row)
        if t not in entries:entries.append(t)
    assert len(set(entries))==len(entries)==75
    return np.asarray(entries)


def arm(layout,v,g):
    pilot=layout[0,:COMMON]
    known=set(map(tuple,pilot[:,:2]-pilot[:,2:]*v))
    paid=[]
    for c in CORE:
        if c in known:continue
        for k in (1,2,3,4):
            site=c-k*v
            r=abs(site+.5).max()
            if g+1.5<=r<=17.5:
                paid.append((*site,-k))
                break
    return finish(pilot,paid,layout[0,COMMON:])


def tracer(rng,n):
    a=rng.uniform(-np.pi,np.pi,n)
    u,v=np.cos(a),np.sin(a)
    x,y=rng.uniform(.12,.42,(2,n))
    y*=rng.choice([-1.,1.],size=n)
    return np.column_stack((rng.uniform(-.5,.5,n),rng.normal(size=(n,2))*.2,
            x*u*u+y*v*v,(x-y)*u*v,x*v*v+y*u*u,
            rng.uniform(-np.pi,np.pi,n),rng.uniform(-1.,1.,size=(n,2))))


def background(q,coef,warp):
    x=(q[...,0]+.5)/SCALE
    y=(q[...,1]+.5)/SCALE
    a,b,c,d,e,f,phase,j,k=[s[:,None]for s in coef.T]
    return a+x*b+y*c+x*x*d*.5+x*y*e+y*y*f*.5+warp*np.sin(phase+8.*(j*x+k*y))


def world(address,v,c,coef,sign,warp):
    q=address[...,:2]-address[...,2:]*v[:,None,:]
    perturb=(q==c[:,None,:]).all(-1)
    return background(q,coef,warp)+sign*perturb


def trend(v,address,z):
    s=address[...,:2]-address[...,2:]*v[:,None,:]
    xy=(s+.5)/SCALE
    x,y=xy[...,0],xy[...,1]
    B=np.stack((np.ones_like(x),x,y,x*x*.5,x*y,y*y*.5),2)
    beta=np.einsum("bik,bk->bi",np.linalg.pinv(B),z)
    return beta,np.einsum("bik,bk->bi",B,beta)


def decode(pilot,packet,addr,layout):
    assert packet.shape==(len(pilot),75) and np.array_equal(packet[:,:27],pilot)
    v=speed(layout,pilot)
    beta,estimate=trend(v,addr,packet)
    # Remove the compact response before a second background fit. This
    # routine never sees the perturbation center, sign or true velocity.
    for _ in range(2):
        impulse=np.where(abs(packet-estimate)>.5,np.sign(packet-estimate),0.)
        impulse[:,:COMMON]=0.
        beta,estimate=trend(v,addr,packet-impulse)
    j=abs(packet[:,COMMON:]-estimate[:,COMMON:]).argmax(1)+COMMON
    b=np.arange(len(v))
    detect=impulse[b,j]
    candidate=addr[b,j,:2]-addr[b,j,2:]*v
    valid=(candidate>=-2).all(1)&(candidate<2).all(1)
    detect=detect*valid
    q=np.asarray(CORE)[None]
    def value(r):
        x,y=np.moveaxis((r+.5)/SCALE,-1,0)
        a,b,c,d,e,f=[w[:,None]for w in beta.T]
        return a+b*x+c*y+.5*d*x*x+e*x*y+.5*f*y*y+detect[:,None]*(r==candidate[:,None]).all(-1)
    return center(value(q)-value(q+v[:,None])),detect


def code(v):
    return (v[:,0]+10)*21+v[:,1]+10


def key(address):
    return ((address[...,2]+4)*36+address[...,0]+18)*36+address[...,1]+18


def plans(g):
    layout,v,p,h,b,visible,y,size=enumerate_cases(g)
    allsites=columns(g,v,p,4)
    paid=shared(allsites,size,return_sites=True)
    fixed=finish(layout[0,:COMMON],paid,layout[0,COMMON:])
    arms=np.zeros((441,75,3),int)
    for velocity in VELOCITIES:
        x=np.asarray(velocity)
        arms[code(x[None])[0]]=arm(layout,x,g)
    return layout,v,p,y,size,fixed,arms

def experiment(g):
    layout,vel,sites,y,mass,fixed,arms=plans(g)
    preferred=layout[NAMES.index("Even" if g==14 else "Dense")]
    assert abs(fixed[:,:2]+.5).max(1).min()>=g+1.5
    v=np.tile(vel,(2,1))
    c=np.tile(sites,(2,1))
    n=len(v)
    rng=np.random.default_rng(650525+g)
    coef=tracer(rng,n)
    kernel=np.asarray(CORE)[None]
    index=np.arange(n)[:,None]
    shuffle=rng.permutation(n)
    # Same noise realization for any policies querying one (x,y,t).
    noise=rng.standard_normal((n,5*36*36),dtype=np.float32)
    out=[]
    for kind,sigma,warp in STRATA:
        pilot=np.broadcast_to(layout[0,:COMMON],(n,COMMON,3))
        obs=world(pilot,v,c,coef,0.,warp)+sigma*noise[index,key(pilot)]
        estimated=speed(layout,obs)
        correct=(estimated==v).all(1)
        if kind=="exact":assert correct.all()
        times=background(kernel,coef,warp)-background(kernel+v[:,None],coef,warp)
        drift=center(times)
        best=arms[code(estimated)]
        orders=[np.broadcast_to(preferred,best.shape),np.broadcast_to(fixed,best.shape),
                 best,best[shuffle],arms[code(v)]]
        for name,address in zip(METHODS,orders):
            assert np.array_equal(address[:,:COMMON],pilot)
            assert abs(address[:,:,:2]+.5).max(2).min()>=g+1.5
            assert (address[:,:,2]>=-4).all()and(address[:,:,2]<=0).all()
            values=[]
            for sign in (-1.,1.):
                target=drift+sign*np.tile(y,(2,1))
                z=world(address,v,c,coef,sign,warp)+sigma*noise[index,key(address)]
                assert np.array_equal(z[:,:COMMON],obs)
                pieces=[decode(a,b,r,layout)for a,b,r in zip(*(np.array_split(item,16)
                                                       for item in (obs,z,address)))]
                final,hit=[np.concatenate(d)for d in zip(*pieces)]
                truth=(address[:,:,:2]-address[:,:,2:]*v[:,None]==c[:,None]).all(-1).any(1)
                err=norm(final-target)
                if kind=="exact":
                    assert np.allclose(err,np.tile(mass,2)*(~truth),rtol=0.,atol=1.e-8)
                    assert np.array_equal(abs(hit)>0,truth)
                values.append(np.column_stack((norm(target),err,correct,truth,
                     (abs(hit)>0)&truth,(abs(hit)>0)&(~truth),norm(final-drift),err*correct,
                     norm(target)*correct)))
            w=np.vstack(values)
            totals=w.sum(0)
            risk=totals[1]/totals[0]
            impulse=totals[1]/(4*mass.sum())
            q=dict(gap=g,setting=kind,method=name,n=len(w),pilot_rank=np.linalg.matrix_rank(
                    features(layout[0,:COMMON])),exact_velocity=totals[2]/len(w),
                    intercept=totals[3]/len(w),detected=totals[4]/len(w),false_detection=totals[5]/len(w),
                    loss=risk,reference=totals[0],absolute=totals[1],loss_by_impulse_mass=impulse,
                    conditional_loss=totals[7]/totals[8] if totals[8] else "")
            out.append(q)
        data={row["method"]:row["loss"]for row in out[-len(METHODS):]}
        print("transfer",g,kind,round(correct.mean(),4),
              *[round(data[k],6)for k in METHODS],flush=True)
        if kind=="exact":
            assert abs(out[-1]["loss_by_impulse_mass"]-out[-3]["loss_by_impulse_mass"])<1.e-8
    return out


def run(home):
    dst=home/PROBE
    result=[]
    for g in GAPS:result.extend(experiment(g))
    table(dst/"tracer.csv",result)
    ar.put(dst/"manifest.json",dict(sha256={"tracer.csv":ar.stamp(dst/"tracer.csv")}))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for k in ("manifest.json","tracer.csv"):
            z.writestr(zipfile.ZipInfo(k),(dst/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    ar.write(home/("tracer65_"+h[:12]+".zip"),buf.getvalue())
    print("archive",h,len(buf.getvalue()),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
