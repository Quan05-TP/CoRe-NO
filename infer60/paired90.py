"""Pairs of field solutions with identical paid current readings.

Finite Fourier sums on a periodic 2D torus. Common latent randomness
projected orthogonally off the difference in current measurement operators.
Projection produces the conditional Gaussian on the coincidence subspace.
This is a mechanism intervention, not an independent PDE benchmark.
"""
from pathlib import Path
import numpy as np,torch,sys,time
from . import layout74 as l
from .design80 import ctr,rms
from .registry import table,ar,save

MODES=("Advect","Disperse","Attenuate","Exchange")
FAMILIES=("Reverse","TwinState","Unseen")
GAPS=(14,4)
# For each draw we have 2J scalar Fourier coefficients per physical state.
J=104
SEEDS=dict(verify=9000047,train=9030417,valid=9060583,final=9090793)
L=160.
CASES=48


def geometry(g):
    H=l.past(g)[0]
    Q=l.array(g)[0]+np.array([0,0,32])
    Y=l.TARGET+np.array([0,0,32])
    assert H.shape==(4060,3)and Q.shape==(75,3)and Y.shape==(32,3)
    return np.vstack((H,Q,Y))


def draw(seed,g,mode,width,shape):
    # Two nonidentical dispersion relations about a common initial time.
    # Amplitude is measured at t=0. k=0 is removed.
    rng=np.random.default_rng(seed)
    axes=np.mgrid[-25:26,-25:26].reshape(2,-1).T
    axes=axes[(axes[:,0]>0)|((axes[:,0]==0)&(axes[:,1]>0))]
    axes=axes[np.linalg.norm(axes,axis=1)<=25]
    a,b=rng.uniform(0.,2.*np.pi,2)
    normal=np.array([np.cos(a),np.sin(a)])
    vel=np.array([np.sin(b),np.cos(b)])
    ratio=rng.uniform(1.,1.65)
    rr=np.sqrt((axes@normal)**2*(ratio**2-1.)+(axes*axes).sum(1))
    log=-.5*((rr-width)/(.43*width))**2
    weight=np.exp(log)
    k=axes[rng.choice(len(rr),J,replace=False,p=weight/weight.sum())]*2.*np.pi/L
    radius=np.linalg.norm(k,axis=1)
    speed=rng.uniform(.63,2.35)
    v=(k@vel)*speed
    c=rng.uniform(.6,2.3)
    attenuation=rng.uniform(.015,.135)
    scale=np.exp(-.18*(radius/(width*2*np.pi/L))**2)
    scale/=np.linalg.norm(scale)
    if mode=="Advect":freq,loss=v,0.*radius
    elif mode=="Disperse":freq,loss=v*radius**2/.28,0.*radius
    elif mode=="Attenuate":freq,loss=v,attenuation*radius**2
    elif mode=="Exchange":freq,loss=c*radius,0.*radius
    else:raise ValueError(mode)
    # Exchange reverses the sign of a hidden initial rate, corresponding
    # to motion on the opposite travelling branch of the wave equation.
    return k,scale,freq,loss,vel,speed,c,attenuation,rng


def operator(coords,k,scale,freq,loss,sign):
    ts=coords[:,2:]
    p=coords[:,:2]@k.T-sign*ts*freq
    amp=scale*np.exp(-loss*ts)
    return np.concatenate((amp*np.cos(p),amp*np.sin(p)),1)


def null(matrix):
    U,D,Vh=np.linalg.svd(matrix,full_matrices=False)
    m=int((D>1.e-12*D[0]).sum())
    return Vh[:m],m,float(D[m-1]/D[0])


def case(seed,g,mode,width,scenario="Reverse",count=1):
    points=geometry(g)
    k,scale,w,loss,v,speed,c,att,rng=draw(seed,g,mode,width,scenario)
    A=operator(points,k,scale,w,loss,1.)
    B=operator(points,k,scale,w,loss,-1.)
    selector=slice(4060,4135)
    if scenario=="Reverse":
        # Same latent coefficients, opposite directions of evolution.
        R,m,cond=null(A[selector]-B[selector])
        common=rng.normal(size=(count,2*J))
        x=common-(common@R.T)@R
        left,right=x@A.T,x@B.T
    elif scenario=="TwinState":
        # Independent latent states constrained by the same current values.
        R,m,cond=null(np.concatenate((A[selector],-B[selector]),1))
        x=rng.normal(size=(count,4*J))
        x=x-(x@R.T)@R
        left,right=x[:,:2*J]@A.T,x[:,2*J:]@B.T
    elif scenario=="Unseen":
        # Conditional on arbitrary hidden forcing, paid readings are
        # identical at every time, via a smooth nonstationary source in
        # the unmeasured region. This is the explicit impossibility case.
        left=rng.normal(size=(count,2*J))@A.T
        right=left.copy()
        amp=rng.normal(size=(count,1))
        sites=points[-16:,:2]+.5
        window=np.exp(-np.sum(sites*sites,axis=1)/3.)
        change=amp*window*sites[:,0]
        right[:,-16:]+=change
        m,cond=0,1.
    else:raise ValueError(scenario)
    scale0=np.maximum(np.maximum(abs(left).max(1),abs(right).max(1)),1.e-10)
    rel=(abs(left[:,selector]-right[:,selector]).max(1)/scale0).max()
    assert rel<5.e-9,(rel,seed,mode)
    # Supply a single copy of the common current packet after verifying
    # the independently evaluated Fourier sums.
    pair=np.stack((left,right),1)
    h=pair[:,:,:4060].astype("f")
    q=pair[:,0,selector].astype("f")
    y=pair[:,:,-16:]-pair[:,:,-32:-16]
    if scenario=="Unseen":assert np.array_equal(h[:,0],h[:,1])
    else:assert not np.any(np.all(h[:,0]==h[:,1],axis=-1))
    return h,q,y,dict(seed=seed,mode=mode,gap=g,scenario=scenario,width=width,rank=m,
                 condition=cond,mismatch=rel,axis0=v[0],axis1=v[1],speed=speed,c=c,diffusion=att)


def units(part,g,m,j):
    return SEEDS[part]+GAPS.index(g)*10000+MODES.index(m)*1000+j


def build(part,g,m,scen,num):
    z=[case(units(part,g,m,i),g,m,(4.8,8.,12.,16.)[i%4],scen)for i in range(num)]
    return (*[np.concatenate(v)for v in zip(*(r[:3]for r in z))],[v[-1]for v in z])


def run(dest,part,slot,total,num):
    start=time.time()
    records=[]
    for j,(g,m)in enumerate((g,m)for g in GAPS for m in MODES):
        if j%total!=slot:continue
        for scen in FAMILIES:
            h,q,y,results=build(part,g,m,scen,num)
            f=dest/f"{m}_{scen}_{g}.npz"
            sha=save(f,h=h,q=q,y=y)
            t=ctr(torch.tensor(y))
            half=.5*rms(t[:,1]-t[:,0])
            ratio=2.*half.sum()/rms(t).sum()
            for i,r in enumerate(results):
                r.update(half=half[i].item(),first=rms(t[i,0]).item(),second=rms(t[i,1]).item())
            ar.put(f.with_suffix(".json"),dict(sha=sha,part=part,n=num,mode=m,gap=g,scenario=scen))
            records+=results
            print(g,m,scen,num,max(r["mismatch"]for r in results),round(float(ratio),5),
                  round(time.time()-start,2),flush=True)
    table(dest/f"diagnose{slot}.csv",records)
    print("end",slot,flush=True)


if __name__=="__main__":
    job,stage,i,total,num=sys.argv[1:]
    assert stage in ("verify","final")
    run(Path(job),stage,int(i),int(total),int(num))
