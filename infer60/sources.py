"""Synthetic source-only experiments. Generated once on the A800 pool."""
from pathlib import Path
import sys, io
import numpy as np
import torch
from reach53 import archive
from reach53.aperture_source import model, sample, GAPS, CORE, WIDTH, choose
from reach53.budget import configure, digest
from reach53.aperture_fit import fixed_actions
from reach53.shell_fit import training
from reach53 import disjoint_source, medium_source

ROLES = ("fit", "choice", "cal", "dev")
BLOCK = 4096
GROUPS = ("Modes","Transient","Steer","Front","Rays","Arc","Tilt","Chirp")
ROWS = len(GROUPS)*3*BLOCK
SALT = 4410200000


def source_seed(stage, slot, group, gi):
    assert stage in range(4) and slot in range(8) and group in range(8) and gi in range(3)
    return SALT + 1000000*stage + 100000*slot + 1000*group + 17*gi


def field(seed, n, g, group, dev="cuda"):
    # Constant-offset, sign, temporal and amplitude nuisance distributions are shared.
    rng = torch.Generator(device=dev).manual_seed(seed)
    def un(a=0., b=1., m=1):
        return a+(b-a)*torch.rand((n,m),device=dev,generator=rng)
    def norm(m=1):
        return torch.randn(n,m,device=dev,generator=rng)
    def log(a,b):
        return un(np.log(a), np.log(b)).exp()
    xy = model(g)[0]
    points = [(i+.5,j+.5,t) for t in range(-4,1) for i,j in xy]
    points.extend((i+.5,j+.5,t) for t in (-1,0) for i,j in CORE)
    x,y,t = torch.tensor(points,device=dev).T.contiguous()
    x,y,t = x[None], y[None], t[None]
    direction = un(-np.pi,np.pi)
    p = x*direction.cos()+y*direction.sin()
    q = y*direction.cos()-x*direction.sin()
    k = log(.008, .48)
    w = log(.005, 1.2)
    decay = log(.001,.47)
    b = un(-1.,1.)
    def ridge():
        return un(-3.14,3.14)
    def phase(j):
        a = ridge() if j else torch.zeros_like(b)
        return p*a.cos()+q*a.sin()
    if group in (0,1,2):
        u = 0.
        for j in range(12):
            m = log(.35,2.6)
            scale = un(.15,1.) if j else 1.
            a = 0. if group==1 else w*un(-1.,1.)*m
            d = decay*m if group==1 else un(-.04,.06)
            r = m*k*phase(j)+(a*t)+ridge()
            if group==2:
                r = r + norm()*t*q*.018
            u = u + norm()*scale*r.sin()*(-d*(t+4.)).exp()/np.sqrt(6.)
    elif group==3:
        bias = un(-22.,22.)
        r = (p + q.square()*un(-.018,.018)-un(-5.,5.)*t+bias)/log(.45,14.)
        u = r.tanh()+norm()*.2*(q*k+w*t+ridge()).sin()
    elif group in (4,5):
        u = 0.
        m = torch.randint(1,5,(n,1),generator=rng,device=dev)
        speed = log(.4,10.)
        for j in range(4):
            r = phase(j)
            if group==5:
                rad = log(18.,180.)
                r = (rad.square()-2.*rad*r+x.square()+y.square()).clamp_min(1.e-6).sqrt()-rad
            h = (r-speed*t+un(-14.,14.))/log(.6,10.)
            s = (.5+h.square()).reciprocal()
            u = u+(j<m)*norm()*(h*un(.0,6.)+ridge()).cos()*s
    elif group==6:
        u = (norm()+p/18.)*(norm()+t*log(.003,.6))
        u = u + norm()*log(.0001,.5)*(q*k+w*t+ridge()).cos()
    elif group==7:
        h = k*p-w*t
        u = (h+.002*q*p*norm()+.035*t.square()*norm()+ridge()).sin()
        u = u+norm()*.35*(k*q+w*t+ridge()).cos()
    else:
        raise ValueError(group)
    # Add a changing common background and an independent measurement scale.
    u = (u+norm()*log(.0005,.2)*t+norm()*.32)*log(.004,10.)
    dt = log(.0185,1.8)
    v,y = u[:,:-32], u[:,-16:]-u[:,-32:-16]
    return sample(v,y,dt,g,seed+4,noise=True)


def file(home,stage,slot):
    return home/"source60a"/f"{ROLES[stage]}{slot}.npy"


@torch.no_grad()
def create(home,slot):
    for stage,role in enumerate(ROLES):
        f = file(home,stage,slot)
        meta = f.with_suffix(".json")
        if not meta.exists():
            z = torch.cat([field(source_seed(stage,slot,j,k),BLOCK,g,j)
                           for j in range(8) for k,g in enumerate(GAPS)])
            assert z.shape==(ROWS,WIDTH) and torch.isfinite(z).all()
            buf = io.BytesIO()
            np.save(buf,z.cpu().numpy(),allow_pickle=False)
            archive.write(f,buf.getvalue())
            archive.put(meta,dict(role=role,slot=slot,rows=ROWS,sha=archive.stamp(f)))
            del z
        print("source",slot,role,verify(home,stage,slot),flush=True)


def verify(home,stage,slot):
    f = file(home,stage,slot)
    info = archive.get(f.with_suffix(".json"))
    assert info==dict(role=ROLES[stage],slot=slot,rows=ROWS,sha=archive.stamp(f))
    return f


def bank(home,stage,slots=range(8)):
    xs = [torch.from_numpy(np.load(verify(home,stage,i),allow_pickle=False)).cuda()
          for i in slots]
    return torch.cat(xs).float()


def study(home,stage):
    if stage==0:
        previous = training(home,0)
    else:
        role = {1:2,2:1,3:3}[stage]
        previous = torch.cat([disjoint_source.bank(home/"src55a",role),
                              medium_source.bank(home/"medium55a",role)])
    return torch.cat([previous,bank(home,stage)]).float()


def prepare(home,seed):
    raw = study(home,0)
    key = digest(raw)
    action = fixed_actions(raw,seed)[:,-1].contiguous()
    return torch.cat([choose(raw,action.long()),raw[:,-16:]],1),key,digest(action)


if __name__=="__main__":
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    create(Path(sys.argv[1]),int(sys.argv[2]))
