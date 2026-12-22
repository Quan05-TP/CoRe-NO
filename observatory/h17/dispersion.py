"""One-dimensional periodic slice of the H15 bulk schemes.

We isolate numerical delay. A homogeneous analytical right-going wave
omits walls, density jumps, aliasing in the data and learning. The CFL
limits and nominal output interval match each solver. No benchmark
target, learned filter or estimated coefficient enters the calculation.
"""
import math,sys,csv
from pathlib import Path
import torch
from ..h15 import riemann

def flux(p,v,z,dt):
    # Identical stencil to reference, with cyclic extension at both ends.
    def jump(i):
        delta=p.roll(-1,-1)-p
        diff=v.roll(-1,-1)-v
        return ((z*diff-delta)/(2*z)).roll(-i,-1),((z*diff+delta)/(2*z)).roll(-i,-1)
    a,b,c,d=map(jump,[-2,-1,0,1])
    q=4*dt
    fac=.5*(1-q/z)
    l1=fac*riemann.mc(b[0],c[0])
    r1=fac*riemann.mc(b[1],a[1])
    l2=fac*riemann.mc(c[0],d[0])
    r2=fac*riemann.mc(c[1],b[1])
    return p-q*(b[1]+c[0]+r2-l2-r1+l1),v-q/z*(b[1]-c[0]+r2+l2-r1-l1)

def experiment(n,scheme):
    wave=scheme=="centered"
    cfl=.625 if wave else .89
    sub=math.ceil(n/101*2*math.sqrt(math.e)/cfl)
    dt=n/(101*sub)
    speed=torch.tensor([.8,1.,1.4,2.,2.8],dtype=torch.double).repeat_interleave(10)[:,None]
    z=4./speed
    freq=torch.arange(1,11).repeat(5).double()[:,None]
    phase=freq*(torch.arange(n)+.5)*2*math.pi/n
    rate=speed*freq*2*math.pi/101
    p=phase.cos()
    v=p/z
    basis=torch.exp(-1j*phase)
    previous=(phase+rate/sub).cos()
    if not wave:
        a,b=riemann.reference(p[:,None],v[:,None],z.expand_as(p)[:,None],2,dt)
        q,u=flux(p,v,z,dt)
        torch.testing.assert_close(a[:,0,3:-3],q[:,3:-3])
        torch.testing.assert_close(b[:,0,3:-3],u[:,3:-3])
    for step in range(sub*50):
        if wave:
            d=.0008
            grad=p.roll(1,-1)+p.roll(-1,-1)-2*p
            p,previous=p+((p-previous)*(1-d)+(speed*dt)**2*grad)/(1+d),p
        else:p,v=flux(p,v,z,dt)
        if (step+1)%sub:continue
        k=(step+1)//sub
        if k not in (8,16,24,50):continue
        ratio=(p*basis).mean(1)*2*torch.exp(1j*rate[:,0]*k)
        lag=ratio.angle()/rate[:,0]
        for i in range(len(speed)):
            yield dict(scheme=scheme,n=n,speed=float(speed[i,0]),cycles=int(freq[i,0]),
                       steps=k,lag_in_frames=float(lag[i]),amplitude=float(abs(ratio[i])))

def write(out):
    torch.set_num_threads(1)
    rows=[r for n,solver in [(180,"centered"),(240,"centered"),(200,"TVD"),(260,"TVD")]
          for r in experiment(n,solver)]
    with out.open("w",newline="")as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
if __name__=="__main__":write(Path(sys.argv[1]))
