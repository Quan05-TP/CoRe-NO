"""Crossed source and medium interventions with an independent CPU integrator.

Two sources and two speed maps generate all four cells of a block.
Cells share the time horizon and resolution. A single observed vector
is sufficient for prediction. The other cells are only training signals.
"""
import math,sys,time,json
from pathlib import Path
import numpy as np
from numba import njit
from . import bank as B

@njit(nogil=True)
def step(prev,u,out,r,first):
    n=u.shape[0]
    half=np.float32(.5 if first else 1.)
    one=np.float32(1.)
    sixteen=np.float32(16.)
    for i in range(1,n-1):
        for j in range(1,n-1):
            a=u[i,j]
            x=u[i+1,j]+u[i-1,j]-a-a
            z=u[i,j+1]+u[i,j-1]-a-a
            if 1<i<n-2:x=(sixteen*x-(u[i+2,j]+u[i-2,j]-a-a))*np.float32(1./12)
            if 1<j<n-2:z=(sixteen*z-(u[i,j+2]+u[i,j-2]-a-a))*np.float32(1./12)
            out[i,j]=(a if first else a+a-prev[i,j])+half*(r[i,j]*r[i,j])*(x+z)
    for a,b in ((0,1),(n-1,n-2)):
        for j in range(1,n-1):
            c=r[a,j]
            out[a,j]=u[b,j]+(c-one)/(c+one)*(out[b,j]-u[a,j])
            c=r[j,a]
            out[j,a]=u[j,b]+(c-one)/(c+one)*(out[j,b]-u[j,a])
    for a,b in ((0,1),(n-1,n-2)):
        for i,j in ((0,1),(n-1,n-2)):
            out[a,i]=np.float32(.5)*(out[b,i]+out[a,j])

@njit(nogil=True)
def run(u0,r,nstep,nf):
    buf=np.empty((nf,20,20),np.float32)
    n=u0.shape[0]
    width=n//20
    u=u0.copy()
    p=np.zeros_like(u)
    v=np.zeros_like(u)
    for k in range(nf):
        for i in range(20):
            for j in range(20):
                s=0.
                for x in range(i*width,(i+1)*width):
                    for z in range(j*width,(j+1)*width):s+=u[x,z]
                buf[k,i,j]=s/(width*width)
        if k<nf-1:
            for m in range(nstep):
                step(p,u,v,r,(m==0 and k==0))
                p,u,v=u,v,p
    return buf

def pressure(source,speed,cut,refine=1):
    n=source.shape[0]
    if source.shape!=speed.shape or n!=source.shape[1] or n%20 or speed.min()<=0:raise ValueError("grid")
    m=math.ceil(float(speed.max())*n/(20.*.485))*refine
    return run(source.astype('f4'),(speed*(n/(20.*m))).astype('f4'),m,cut+3)

def sources(rng,layer):
    margin=.096 if layer else .168
    k=rng.integers(2,7)
    return np.column_stack((rng.uniform(margin,1.-margin,(k,2)),
                            rng.uniform(.027,.072,k),np.ones(k)))

def pressure0(t,s,layer):
    x=t[:,None]
    y=t[None,:]
    u=np.zeros((len(t),len(t)))
    for a,b,w,h in s:u+=h*np.exp(-.5*((x-a)**2+(y-b)**2)/w**2)
    if layer:u/=u.max()
    return u

def medium(rng,t,layer):
    x=t[:,None]
    y=t[None,:]
    if layer:
        k=rng.integers(3,7)
        z=rng.uniform(.382,.94,size=k)
        f=np.full((len(t),len(t)),z[0])
        for j in range(1,k):
            h=np.arange(1,11)
            a=rng.uniform(0.,1.,10)
            profile=np.sin(2*np.pi*x*h)@(a/h)
            wall=(j+.28*profile/np.abs(profile).max()+rng.uniform(-.17,.17))/k
            f=np.where(y>wall[:,None],z[j],f)
        return f.T if rng.random()<.18 else f
    f=np.full((len(t),len(t)),rng.uniform(.503,.806))
    for a,b in ((.25,.25),(.25,.75),(.75,.25),(.75,.75)):
        dx,dy=rng.uniform(-.31,.31,2)
        s=rng.uniform(.085,.166)
        amp=rng.uniform(.233,.63)
        f+=amp*np.exp(-.5*((x-a-dx)**2+(y-b-dy)**2)/s**2)
    return f

def block(seed,layer,n):
    rng=np.random.default_rng(seed)
    t=(np.arange(n)+.5)/n
    e=sources(rng,layer)
    q=medium(rng,t,layer)
    f=0
    if rng.random()<.5:
        e2=e.copy()
        j=rng.integers(len(e))
        e2[j,:2]+=rng.normal(size=2)*rng.uniform(.012,.067)
        e2[j,2]*=rng.uniform(.88,1.19)
        f+=1
    else:e2=sources(rng,layer)
    if rng.random()<.5:
        q2=q*np.exp(rng.choice([-1.,1.])*rng.uniform(.025,.17))
        f+=2
    else:q2=medium(rng,t,layer)
    gain=rng.uniform(.973,1.027)
    a,b=pressure0(t,e,layer),pressure0(t,e2,layer)
    cut=18 if layer else 13
    return (a,b),(gain*q,gain*q2),cut,f

def simulate(seed,layer,n=80,refine=1):
    src,c,cut,flag=block(seed,layer,n)
    fields=np.stack([pressure(p,v,cut,refine)for p in src for v in c])
    return fields,flag

def project(fields):
    # Preserve only the traces, central increments and five depth labels.
    a=fields[:,-15:]
    grid=json.loads(Path(__file__).with_name("geometry.json").read_bytes())
    i,j,t=np.transpose(grid["grid"])
    x=a[:,12+t,i,j]
    d=np.diff(a[:,-7:,5:15,5:15],axis=1)[:,[0,2,3,4,5]]
    y=d[:,-1,3:7,3:7].reshape(len(x),16)
    if not np.isfinite(d).all()or not np.isfinite(x).all():raise ValueError("numerics")
    return np.column_stack([x,y]),d.reshape(len(d),500)

def timing():
    for layer in (False,True):
        simulate(731,layer)
        for n in (60,80,100):
            start=time.perf_counter()
            samples=[]
            for i in range(64):
                samples.append(simulate(37622+i,layer,n)[0][0])
            print("elapsed",n,"layer",layer,round(time.perf_counter()-start,2),flush=True)
            u=np.stack(samples)
            x=project(u)[0]
            z,y,s=B.split(B.select(x,"Twelve"))
            print("med abs",np.round(np.median(u.mean((2,3)),0)[::4],4),
                  "speed",np.round(np.median(B.rms(z[:,:8]-z[:,8:16])),4),
                  "endpoint",np.round(np.median(B.rms(y)),5),"energy",np.round(np.median(u.std((2,3)),0)[::4],4),flush=True)

if __name__=="__main__" and sys.argv[1]=="time":timing()
