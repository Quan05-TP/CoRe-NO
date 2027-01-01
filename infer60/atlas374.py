"""Continuous thermal response dictionary on fixed, synthetic coefficients only."""
from pathlib import Path
import sys,math
import numpy as np
import torch
from . import heat372 as h
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
ROOT="atlas374a"
LOCK="fc61ab2405be418960c9c9317ac2bb058bb67adac3a3aabf7a4d6deabe2c5881"
K=18
SHAPES=((12,4),(24,12),(32,24),(24,12))
def grid():
    z=torch.cos(h.gpu(range(K))*math.pi/(K-1))
    u,v=torch.meshgrid(z,z,indexing="ij")
    return torch.stack([u.flatten(),v.flatten()],1)
def material(a):
    lo=h.gpu([3,3]).log()
    hi=h.gpu([30,20]).log()
    return torch.exp(lo+(hi-lo)*(.5+.5*a))
def normalized(a):
    lo=h.gpu([3,3]).log()
    hi=h.gpu([30,20]).log()
    return 2.*(a.log()-lo)/(hi-lo)-1.
def bary(u):
    # Stable cardinal polynomials via a discrete cosine transform.
    x=u.flatten()[:,None]
    basis=[torch.ones_like(x),x]
    for i in range(2,K):basis.append(2*x*basis[-1]-basis[-2])
    nums=h.gpu(range(K))
    D=torch.cos(nums[:,None]*nums[None]*math.pi/(K-1))*2/(K-1)
    D[:,[0,-1]]*=.5
    D[[0,-1],:]*=.5
    return torch.cat(basis,1)@D
def interp(a):
    q=bary(a[:,0])
    u=bary(a[:,1])
    return (q[:,:,None]*u[:,None]).flatten(1)
def analytical_inner(data,sub,orig):
    ambient,_=orig(data,sub)
    t=h.gpu(range(1,96*sub+1))/sub
    pulse=lambda l,r:((t>=l)&(t<r)).double()
    sin=lambda x:torch.sin(2*math.pi*x)
    c=.85+.18*sin((t-6)/24)+.08*sin(t/8)+.30*pulse(78,90)
    b=1.+.22*sin((t-4)/24)+.1*sin(t/12)+.35*pulse(54,66)
    a=.72+.15*sin((t-9)/24)+.06*sin(t/6)+.25*pulse(30,42)+.20*pulse(78,90)
    load=torch.stack([c,c,b,a])
    assert torch.allclose(load[:,sub-1::sub],data[:,1:,1],atol=1.e-5,rtol=1.e-5)
    return ambient,load.reshape(4,96,sub).square()
def coordinates():
    table=grid()
    assert table.shape==(K*K,2)
    assert (interp(table)-torch.eye(K*K,device="cuda")).abs().max()<1.e-10
    assert (normalized(material(table))-table).abs().max()<1.e-12
    return table
def run(root,home,i):
    j=i%4
    side=i//4
    f=home/h.ROOT/"sealed.json"
    assert ar.stamp(f)==LOCK
    nx,sub=SHAPES[j]
    data=h.weather(home)
    if j<3:
        # Use the continuous public loading law. Keep case 3 as a timing-control branch.
        orig=h.drives
        def custom(data0,n):return analytical_inner(data0,n,orig)
        h.drives=custom
    z=coordinates()
    # Interpolation held-out coefficients do not use any public temperatures.
    rng=torch.Generator(device="cuda").manual_seed(9251+side)
    tests=torch.rand((12,2),device="cuda",dtype=h.DTYPE,generator=rng)*1.92-.96
    whole=torch.cat([z[side::2],tests])
    q=material(whole)
    t=tick()
    sense=[];fields=[]
    for chunk in q.split(8):
        s,x=h.response(data,*chunk.unbind(1),nx,sub)
        sense.append(s)
        fields.append(x)
    a,b=torch.cat(sense),torch.cat(fields)
    dt=tick()-t
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    path=root/f"data{i}.npz"
    sha=save(path,s=a.cpu().numpy(),f=b.cpu().numpy(),z=whole.cpu().numpy())
    ar.put(root/f"job{i}.json",dict(i=i,case=j,side=side,sha=sha,path=path.name,nx=nx,sub=sub,
           hours=96,days=4,records=len(a),seconds=dt))
    print("end",i,len(a),dt,flush=True)
def read(root,j,records=None):
    tabs=[]
    for side in range(2):
        i=j+side*4
        d=ar.get(root/f"job{i}.json")if records is None else records[i]
        f=root/d["path"]
        assert ar.stamp(f)==d["sha"] and d["i"]==i
        with np.load(f,allow_pickle=False)as z:tabs.append({k:z[k]for k in z.files})
    def assemble(k):
        u,v=(x[k]for x in tabs)
        paired=np.stack([u[:-12],v[:-12]],1).reshape(K*K,*u.shape[1:])
        test=np.concatenate([u[-12:],v[-12:]])
        return paired,test
    return [assemble(k)for k in ("z","s","f")]
def summary(root,home):
    rows=[]
    rec=[ar.get(root/f"job{i}.json")for i in range(8)]
    for j in range(4):
        (z,u),(s,s1),(f,f1)=read(root,j,rec)
        # Independent NumPy Chebyshev inversion on CPU.
        design=lambda a:np.polynomial.chebyshev.chebvander2d(*a.T,[K-1,K-1])
        W=design(u)@np.linalg.inv(design(z))
        for what,m,t in (("field",f,f1),("sensor",s,s1)):
            d=(W@m.reshape(len(m),-1)).reshape(t.shape)-t
            rows.append(dict(case=j,nx=SHAPES[j][0],sub=SHAPES[j][1],kind=what,count=len(t),
                         infinity=float(np.abs(d).max()),rmse=float(np.mean(d*d)**.5)))
            print(j,what,rows[-1]["infinity"],rows[-1]["rmse"])
            assert rows[-1]["infinity"]<.001
    table(root/"check.csv",rows)
    ar.put(root/"sealed.json",dict(input=LOCK,records=rec,check=ar.stamp(root/"check.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["check.csv","sealed.json"],"pack374_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
