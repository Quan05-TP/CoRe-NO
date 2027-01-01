"""Independent separable finite-volume heat response. No evaluation temperatures or public sensors fitted."""
import sys,csv,math,json
from pathlib import Path
import numpy as np
import torch
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
from . import fetch370
ROOT="heat372a"
LOCK="86b9623e1fc0cf68223c070226048eddce6e8845b1694a8c07ea23c7c86157e9"
DATES=("2022-06-01","2022-07-01","2022-07-10","2022-08-15")
SENS=((.16,.24),(.28,.60),(.52,.72),(.64,.96),(.30,.68))
DTYPE=torch.float64
C=1.8e6
def gpu(v):return torch.as_tensor(v,device="cuda",dtype=DTYPE)
def checked(home,key):
    p=home/fetch370.ROOT/"sealed.json"
    assert ar.stamp(p)==LOCK
    info=ar.get(p)
    assert info["commit"]==fetch370.REV
    r=next(t for t in info["files"]if t["path"]==key)
    f=p.parent/r["file"]
    assert ar.stamp(f)==r["sha"]
    return f
def weather(home):
    p=checked(home,"data/historical_forcing.csv")
    with p.open(encoding="utf-8-sig")as f:rows=list(csv.DictReader(f))
    assert len(rows)==388
    assert sorted({r["window_start_utc"][:10]for r in rows})==list(DATES)
    z=[]
    for day in DATES:
        part=sorted([r for r in rows if r["window_start_utc"][:10]==day],key=lambda r:int(r["hour"]))
        assert [int(r["hour"])for r in part]==list(range(97))
        z.append([[float(r["ambient_grid_C"]),float(r["load_pu"])]for r in part])
    return gpu(z)
def weights(x,n,dx):
    # Bilinear interpolation on the grid of cell centres.
    v=(x/dx-.5).clamp(0,n-1)
    return (1.-(v[:,None]-gpu(range(n))[None]).abs()).clamp_min(0)
def geometry(nx):
    ny=nx*3//2
    dx=.8/nx
    x=(gpu(range(nx))+.5)*dx
    y=(gpu(range(ny))+.5)*dx
    major=sum((-.5*((x-c)/.075).square()).exp()for c in (.26,.54))
    minor=(-.5*((y-.63)/.24).square()).exp()
    g=minor[:,None]*major[None]
    g=g/g.mean()
    b=torch.zeros_like(g)
    b[[0,-1],:]+=1.
    b[:,[0,-1]]+=1.
    return g,b
def side(n,q):
    z=torch.eye(n,device=q.device,dtype=q.dtype)
    diff=z[1:]-z[:-1]
    A=(diff.T@diff)[None].expand(len(q),-1,-1).clone()
    A[:,0,0]+=q
    A[:,-1,-1]+=q
    return A
def project(nx):
    ny=nx*3//2
    dx=.8/nx
    x=(gpu(range(12))+.5)*(.8/12)
    y=(gpu(range(18))+.5)*(.8/12)
    tx=weights(x,nx,dx)
    ty=weights(y,ny,dx)
    s=gpu(SENS)
    sx=weights(s[:,0],nx,dx)
    sy=weights(s[:,1],ny,dx)
    return tx,ty,sx,sy
def drives(data,sub):
    # Backward Euler, piecewise-linear interpolation at the right endpoint.
    # The use of interpolation rather than analytic sub-hourly loading is explicit.
    j=gpu(range(1,sub+1))/sub
    t=data[:,:-1,None,:]*(1.-j[None,None,:,None])+data[:,1:,None,:]*j[None,None,:,None]
    y=t[...,0]-20.
    g=t[...,1].square()
    return y,g
def kernel(data,k,h,nx=12,sub=4):
    # Simulate temperature excess in three directions. Convolve hourly blocks exactly.
    ny=nx*3//2
    assert k.ndim==h.ndim==1 and len(h)==len(k)
    dx=.8/nx
    dt=3600./sub
    a=dt*k/(C*dx**2)
    q=h*dx/(k+.5*h*dx)
    g,b=geometry(nx)
    u,v=torch.linalg.eigh(side(nx,q))
    s,t=torch.linalg.eigh(side(ny,q))
    l=s[:,:,None]+u[:,None,:]
    d=(1.+a[:,None,None]*l).reciprocal()
    basis=torch.stack([torch.ones_like(g),b,g])
    shapes=(t.transpose(1,2)[:,None]@basis[None]@v[:,None])
    factors=torch.stack([torch.full_like(k,250*dt/C),a*q,torch.full_like(k,950*dt/C)],1)
    shapes=shapes*factors[:,:,None,None]
    weather0,gen=drives(data,sub)
    # Impulse response at each hour. First step of a block receives d^sub.
    ds=d.flatten(1)[:,:,None]**gpu(range(sub,0,-1))
    base=(ds.sum(-1)).unsqueeze(-1)
    r0=(base*shapes[:,0].flatten(1)[:,:,None]).unsqueeze(1)
    r1=(base*shapes[:,1].flatten(1)[:,:,None]).unsqueeze(1)
    u0=ds[:,None]@weather0.transpose(1,2)[None]*shapes[:,None,1].flatten(2)[:,:,:,None]
    u1=ds[:,None]@gen.transpose(1,2)[None]*shapes[:,None,2].flatten(2)[:,:,:,None]
    # order: background at b=0 and multiplier=1, offset increment, multiplier increment
    changes=torch.stack([u0+u1+r0,r1.expand_as(u0),u1],2)
    lag=d.flatten(1)[:,:,None]**(gpu(range(96))*sub)
    ker=torch.fft.rfft(lag,n=192)
    terms=torch.fft.irfft(torch.fft.rfft(changes,n=192)*ker[:,None,None],n=192)[...,:96]
    return terms.transpose(-1,-2).contiguous(),v,t
def output(terms,v,t,nx,field=True):
    n=len(terms)
    tx,ty,sx,sy=project(nx)
    V=sx@v
    T=sy@t
    H=(T[:,:,:,None]*V[:,:,None,:]).flatten(2)
    sensor=(terms.view(n,-1,H.shape[-1])@H.transpose(-1,-2)).reshape(n,-1,3,96,5)
    if not field:return sensor
    V=tx@v
    T=ty@t
    blocks=terms.reshape(n,-1,nx*3//2,nx)
    z=T[:,None]@blocks@V.transpose(-1,-2)[:,None]
    return sensor,z.reshape(n,-1,3,96,216)
def response(data,k,h,nx=12,sub=4,field=True):
    return output(*kernel(data,k,h,nx,sub),nx,field)
def direct(data,k,h,nx,sub,off,extra):
    # Independent dense solve of the backward-Euler equations on an artificial parameter vector.
    ny=nx*3//2
    dx=.8/nx
    rate=3600./(sub*C)
    g,b=geometry(nx)
    y,l=drives(data,sub)
    z=1./(.5*dx/k+1./h)
    count=nx*ny
    A=torch.eye(count,dtype=data.dtype,device="cuda")
    for j in range(count):
        for q in ([j+nx]if j+nx<count else [])+([j+1]if j%nx!=nx-1 else []):
            u=k*rate/dx**2
            A[j,j]+=u
            A[q,q]+=u
            A[j,q]-=u
            A[q,j]-=u
    A.diagonal().add_(b.flatten()*rate*z/dx)
    inv=torch.linalg.inv(A)
    P=gpu(np.zeros((len(data),count)))
    out=[]
    budget=[]
    for j in range(96):
        for a in range(sub):
            start=P
            term=250.+950*(1.+extra)*l[:,j,a,None]*g.flatten()
            r=term+z/dx*(y[:,j,a,None]+off)*b.flatten()
            P=(P+rate*r)@inv
            change=(P-start).sum(1)/rate
            heat=(r-P*z/dx*b.flatten()).sum(1)
            budget.append((change-heat).abs().max()*dx**2)
        out.append(P)
    full=torch.stack(out,1).reshape(len(data),96,ny,nx)
    tx,ty,sx,sy=project(nx)
    s=((sy@full)*sx).sum(-1)
    common=(ty@full@tx.T).flatten(-2)
    return s,common,float(torch.stack(budget).max())
def small(root,home,i):
    t=tick()
    data=weather(home)
    nx=12
    sub=(4,6)[i%2]
    k=5.+i*2.1
    h=4.+i*.77
    off=i*.71-3.32
    a=.022*i-.081
    p,f=response(data,gpu([k]),gpu([h]),nx,sub)
    mix=lambda v:v[0,:,0]+off*v[0,:,1]+a*v[0,:,2]
    sp,fp,z=direct(data,k,h,nx,sub,off,a)
    er1=float((mix(p)-sp).abs().max())
    er2=float((mix(f)-fp).abs().max())
    assert max(er1,er2)<1.e-9 and z<1.e-6,(er1,er2,z)
    medium=(12,24,32,48)[i%4]
    sub2=(4,12,24,48)[i%4]
    t1=tick()
    s,xx=response(data,gpu(np.linspace(5.,19.,8)),gpu(np.linspace(6.,15.,8)),medium,sub2)
    assert s.shape==(8,4,3,96,5) and xx.shape==(8,4,3,96,216)
    assert torch.isfinite(xx).all()
    ar.put(root/f"c{i}.json",dict(i=i,k=k,h=h,off=off,extra=a,sensor=er1,field=er2,balance=z,
                    sub=sub,nx=medium,sub2=sub2,seconds=tick()-t1,full=tick()-t))
    print("end",i,er1,er2,z,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[ar.get(root/f"c{i}.json")for i in range(8)]
    table(root/"proof.csv",rows)
    print("max",max(r["sensor"]for r in rows),max(r["field"]for r in rows),max(r["balance"]for r in rows))
    print("time",[(r["nx"],round(r["seconds"],3))for r in rows])
    ar.put(root/"sealed.json",dict(files=LOCK,proof=ar.stamp(root/"proof.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["proof.csv","sealed.json"],"pack372_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:small(root,home,int(job))
