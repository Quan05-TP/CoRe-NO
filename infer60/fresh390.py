"""New simulated media and source populations. This module is the data steward, not an estimator."""
from pathlib import Path
import math,sys,numpy as np,torch
from torch.nn import functional as F
from . import sound363 as w,test373 as v,linear348 as lin
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="fresh390a"
def generator(seed):return torch.Generator(device="cuda").manual_seed(seed)
def medium(j):
    rng=generator(438009+j)
    r=torch.linspace(-1,1,128,device="cuda")
    u,v=torch.meshgrid(r,r,indexing="ij")
    def sample(n,k):
        z=F.interpolate(torch.randn(1,1,n,k,device="cuda",generator=rng),size=(128,128),mode="bicubic",align_corners=False)[0,0]
        return (z-z.mean())/z.std()
    if j<4:
        A=((4,4),(7,6),(12,5),(4,14))[j]
        z=sample(*A)+.18*sample(A[0]*2,A[1]*2)
    elif j in (4,5):
        t=(u if j==4 else v)+.13*torch.sin(4*(v if j==4 else u)+.2)
        z=(t+.52).mul(37.).tanh()-(t+.15).mul(40.).tanh()+.65*(t-.34).mul(31.).tanh()+.13*sample(4,3)
    elif j==6:
        z=-1.7*torch.exp(-((u+.23)**2+(v+.13)**2)/.13)+1.1*torch.exp(-((u+.57)**2+(v-.21)**2)/.044)+.055*sample(5,5)
    else:
        z=sample(18,14)*.42+(u+.45+.095*torch.cos(v*7)).mul(45.).tanh()
    z=(z-z.mean())/z.std()
    return (2770.+1090.*(z*.64).tanh())[None,None].contiguous()
def sources(n,curved,g):
    # Infinite supporting line with smooth finite endpoint cap. Curved shifts use a parabolic centerline.
    r=torch.arange(128,device="cuda",dtype=torch.float32)-63.5
    a,b=torch.meshgrid(r,r,indexing="ij")
    U=lambda:torch.rand((n,1,1),generator=g,device="cuda")
    count=(U()*6).long()+2
    A=torch.zeros(n,128,128,device="cuda")
    for q in range(7):
        p=U()*math.pi
        x=a-U()*104.+52.;y=b-U()*104.+52.
        u=x*p.sin()+y*p.cos();v0=x*p.cos()-y*p.sin()
        length=U()*35.+12.
        width=U()*1.25+.68
        bend=(U()-.5)*1.35 if curved else 0.
        t=v0-bend*u.square()/length
        d=t.square()+(u.abs()-length).relu().square()
        z=torch.sigmoid((width**2-d)*2.)
        A=torch.maximum(A,z*(.62+.38*U())*(count>q))
    return A.flatten(1)
def batch(n,curved,seed):
    g=generator(seed)
    return torch.cat([sources(min(n-i,128),curved,g)for i in range(0,n,128)])
def make(root,home,i):
    t=w.warm()
    c=medium(i)
    assert 1400<c.min()and c.max()<4000
    wave=w.Wave()
    M=v.operator(wave,c).float()
    R=lin.resize(dtype=torch.float32)
    X=lin.reduce(batch(3000,False,621739),R)
    hidden=lin.reduce(batch(6000,False,192471),R)
    Y=hidden@M
    assert X.norm(dim=1).min()>0 and Y.norm(dim=1).min()>0
    coord=torch.randn(4096,2,device="cuda",generator=generator(4822))
    short0=hidden@coord
    del hidden
    # Separate domains. No query wave is used during fitting.
    test=torch.cat([batch(256,False,447769),batch(256,True,111317)])
    Z=lin.reduce(test,R)
    obs=Z@M
    actual=wave.forward(Z[:24],w.coefficient(c))[0]
    gap=float((actual-obs[:24]).norm()/actual.norm())
    assert gap<3.e-5
    # Exact duplicates would invalidate this separation.
    short=torch.cat([X,Z])
    hashes=torch.unique(torch.cat([short@coord,short0]),dim=0)
    assert len(hashes)==len(short)+len(short0)
    files={}
    for name,data in (("observed",dict(x=X,y=Y)),("query",dict(y=obs)),("truth",dict(c=c,x=test))):
        files[name]=save(root/f"{name}{i}.npz",**{k:v.cpu().numpy()for k,v in data.items()})
    ar.put(root/f"r{i}.json",dict(i=i,files=files,gap=gap,seconds=tick()-t))
    print("end",i,round(gap,8),round(tick()-t,2),flush=True)
def summary(root,home):
    ledger=[ar.get(root/f"r{i}.json")for i in range(8)]
    for i,row in enumerate(ledger):
        for name,sha in row["files"].items():assert ar.stamp(root/f"{name}{i}.npz")==sha
    ar.put(root/"sealed.json",dict(records=ledger))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json"],"pack390_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:make(root,home,int(job))
