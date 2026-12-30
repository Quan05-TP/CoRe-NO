"""Generic source scenes with moving/splitting interfaces and sparse change.

No fitted data, target archive, target equation, material or target metadata.
Random signed units and unknown offsets. The same geometry, external noise,
measurement costs and target as the original source studies.
"""
from pathlib import Path
import io, sys, time
import numpy as np
import torch
from reach53 import archive as ar
from reach53.aperture_source import model,sample,WIDTH,GAPS,CORE,choose
from reach53.aperture_fit import fixed_actions
from reach53.budget import configure,digest
from .sources import study as prior

KINDS=("Sweep","PulseBand","Ring","Nest","Filament","Threshold","Displace","Switch")
ROLES=("fit","choice","validation")
M=6144
ROWS=3*len(KINDS)*M
DEST="media65a"


@torch.no_grad()
def field(seed,n,g,kind,device="cuda"):
    rng=torch.Generator(device=device).manual_seed(seed)
    def u(a=0.,b=1.,k=1):
        return a+(b-a)*torch.rand(n,k,generator=rng,device=device)
    def r():return torch.randn(n,1,generator=rng,device=device)
    def log(a,b):return u(np.log(a),np.log(b)).exp()
    sites=model(g)[0]
    coords=[(i+.5,j+.5,t)for t in range(-4,1)for i,j in sites]
    coords+=[(i+.5,j+.5,t)for t in (-1,0)for i,j in CORE]
    x,y,t=torch.tensor(coords,dtype=torch.float32,device=device).T.contiguous()[:,None]
    a=u(-np.pi,np.pi)
    p=x*a.cos()+y*a.sin()
    q=y*a.cos()-x*a.sin()
    speed=log(.055,6.)
    width=log(.18,5.)
    t0=t+1.
    shift=u(-25.,25.)*torch.where(u()<.33,.18,1.)
    d=p-speed*t0+shift
    bend=q*q*u(-.028,.028)+u(.03,2.)*torch.sin(q*log(.025,.4)+u(0.,6.28)+t0*r()*.12)
    age=r()*.13
    amp=(1.+t0*age).clamp(.05,2.)
    if kind==0:
        v=torch.tanh((d+bend)/width)*amp
    elif kind==1:
        band=log(2.,24.)
        z=d+bend
        v=((z/width).sigmoid()-((z-band)/(width*log(.45,4.))).sigmoid())*amp
    elif kind in (2,3):
        def patch():
            x0,y0=u(-26.,26.),u(-26.,26.)
            rho=((p-x0-r()*t0).square()+((q-y0-r()*t0)*log(.56,1.85)).square()+.01).sqrt()
            return (log(3.,30.)+t0*speed*r()-rho)/width
        z=patch()
        if kind==3:z=torch.maximum(z,patch())
        v=z.tanh()*amp
    elif kind in (4,5):
        radial=log(.04,.96)
        v=0.
        drift=u(-1.,1.)
        for j in range(7):
            k=radial*log(.65,1.75)
            ang=u(0.,6.28)
            phi=(p*ang.cos()+q*ang.sin())*k+u(0.,6.28)
            rate=drift*k*speed*ang.cos()+r()*.1
            v=v+r()*torch.sin(phi+t0*rate)/np.sqrt(3.5)
        if kind==4:v=torch.tanh(v*log(.55,6.))
        else:v=(v+u(-1.8,1.5)).relu()**2
    elif kind==6:
        # A sharp front in a background transported at a different velocity.
        w=log(.08,1.)*torch.sin((q-u(-4.,4.)*t0)*log(.05,.6)+u(-3.,3.))
        v=w+((d+bend)/width).tanh()*amp
    else:
        # Independent interior events can be unobservable even with all six options.
        loc=torch.sqrt((x-u(-4.,4.)).square()+(y-u(-4.,4.)).square()+.001)
        event=(1.-loc/log(1.6,10.)).relu().square()*t0
        v=(d/width).tanh()+r()*event*log(.06,3.)
    # Some worlds contain nearly constant patches and discretized signals.
    quant=log(.001,.08)
    v=torch.where(u()<.18,(v/quant).round()*quant,v)
    v=(v*torch.where(u()<.5,1.,-1.)+r()*.65+t*log(.0001,.05)*r())*log(.004,10.)
    y=v[:,-16:]-v[:,-32:-16]
    return sample(v[:,:-32],y,log(.0185,1.8),g,seed+1,noise=True)


def src(home,role,slot):
    return home/DEST/(ROLES[role]+str(slot)+".npy")


def seed(role,slot,j,k):
    return 7450000000+10000000*role+100000*slot+1000*j+10*k


def produce(home,slot):
    configure()
    for role in range(3):
        f=src(home,role,slot)
        meta=f.with_suffix(".json")
        if not meta.exists():
            z=torch.cat([field(seed(role,slot,j,k),M,g,j)
                 for j in range(8)for k,g in enumerate(GAPS)])
            assert z.shape==(ROWS,WIDTH)and z.isfinite().all()
            buf=io.BytesIO()
            np.save(buf,z.cpu().numpy(),allow_pickle=False)
            ar.write(f,buf.getvalue())
            ar.put(meta,dict(stage=role,lane=slot,sha=ar.stamp(f),rows=ROWS))
            del z
        verify(f,slot,role)
        print("source",role,slot,flush=True)


def verify(f,slot,role):
    assert ar.get(f.with_suffix(".json"))==dict(stage=role,lane=slot,sha=ar.stamp(f),rows=ROWS)


def additions(home,role,slots=range(8)):
    arrays=[]
    for slot in slots:
        f=src(home,role,slot)
        for j in range(600):
            if f.with_suffix(".json").exists():break
            time.sleep(1.)
        verify(f,slot,role)
        arrays.append(torch.from_numpy(np.load(f,allow_pickle=False)).cuda())
    return torch.cat(arrays)


def dataset(home,role):
    assert role in (0,1)
    return torch.cat([prior(home,role),additions(home,role)])


def prepare(home,fix):
    source=dataset(home,0)
    actions=fixed_actions(source,fix)[:,-1].contiguous()
    data=torch.cat([choose(source,actions.long()),source[:,-16:]],1)
    return data,digest(source),digest(actions)


if __name__=="__main__":
    dest,slot,home=sys.argv[1:]
    assert dest==DEST
    produce(Path(home),int(slot))
    print("end",slot)
