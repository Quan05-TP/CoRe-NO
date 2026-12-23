"""Refine with the same source coefficients. Never retune a witness for a finer replay."""
from pathlib import Path
import json,sys,time,math
import numpy as np
from . import twins as T,crosswave as C,bank as B

def background(seed,layer,n):
    if not layer:return C.medium(np.random.default_rng(seed),(np.arange(n)+.5)/n,False)
    # Layer interfaces in the original experiment used the maximum over
    # the 80-point sampling grid. Keep that exact constant at every n.
    rng=np.random.default_rng(seed)
    x=(np.arange(n)+.5)/n
    y=(np.arange(80)+.5)/80
    k=rng.integers(3,7)
    z=rng.uniform(.382,.94,size=k)
    f=np.full((n,n),z[0])
    for j in range(1,k):
        h=np.arange(1,11)
        a=rng.uniform(0.,1.,10)
        def curve(t):return np.sin(2*np.pi*t[:,None]*h)@(a/h)
        wall=(j+.28*curve(x)/np.abs(curve(y)).max()+rng.uniform(-.17,.17))/k
        f=np.where(x[None,:]>wall[:,None],z[j],f)
    return f.T if rng.random()<.18 else f

def material(seed,layer,n):
    t=(np.arange(n)+.5)/n
    z=background(seed,layer,n)
    x,y=np.meshgrid(t-.5,t-.5,indexing="ij")
    bump=np.where(np.maximum(abs(x),abs(y))<.25,np.cos(2*np.pi*x)**2*np.cos(2*np.pi*y)**2,0.)
    return z*(1.+.28*bump),z*(1.-.28*bump)

def replay(u,media,cut,refine):
    a,b=media
    # Choose the same substep count for both media to isolate the
    # physical contrast from integrator-dependent phase shifts.
    n=len(a)
    steps=math.ceil(max(a.max(),b.max())*n/(20.*.485))*refine
    def simulate(w):
        z=C.run(u.astype("f4"),(w*n/(20.*steps)).astype("f4"),steps,cut+3)
        return C.project(z[None])[0][0].astype(float)
    return simulate(a),simulate(b)

def solve(seed,layer,size=14):
    old,weights=T.solve(seed,layer,80,size,2)
    pos=T.centres(size)
    sf=T.shapes(80,pos)
    scale={k:B.rms(w@sf.reshape(len(w),-1))for k,w in weights.items()}
    info=dict(kind=old["kind"],seed=seed,grids={},weights={k:w.tolist()for k,w in weights.items()})
    for n in (80,120,160,240,320):
        a,b=material(seed,layer,n)
        if n==80:
            for orig,y in zip(T.material(seed,layer,n),(a,b)):np.testing.assert_allclose(y,orig,rtol=1.e-12)
        shapes=T.shapes(n,pos)
        g={}
        for k,w in weights.items():
            u=(w@shapes.reshape(len(w),-1)/scale[k]).reshape(n,n)
            x,y=replay(u,(a,b),18 if layer else 13,2)
            g[k]=T.rates(x,y)
        info["grids"][n]=g
    return info

def run(dest,count):
    tic=time.perf_counter()
    out=[]
    for j in range(count):
        for layer in (True,False):
            r=solve(541787+j*97,layer)
            for k in r["weights"]:
                print(j,r["kind"],k,*[round(u[k]["noise"]*100,4)for u in r["grids"].values()],
                  "hold",round(r["grids"][320][k]["hold"],4),
                  "sec",round(time.perf_counter()-tic,1),flush=True)
            out.append(r)
    with dest.open("x",encoding="utf-8")as f:json.dump(out,f,allow_nan=False,indent=1)

if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]))
