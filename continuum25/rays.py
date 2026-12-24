"""Joint phase recovery with source constraints in receiver coordinates."""
import sys,time,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from transfer24 import paths as V
from . import medium as U
I,P,B,H=V.I,V.P,V.B,V.H


def readout(a,n,m,cut):
    c=n//20
    u=a[1+(cut+np.arange(-2,3))*m,8*c:12*c,5*c:15*c]
    return np.diff(u.reshape(5,4,c,10,c).mean(axis=(2,4)),axis=0).ravel()


def start(q,base,layer,kind,n):
    r=len(q)
    p=np.r_[q.ravel(),np.zeros(U.dimension(kind,layer,n))]
    # Bound positions and widths in coarse cell units.
    width=.74 if layer else .47
    margin=1.99 if layer else 3.10
    a,b=(margin,20.-margin),(width-.075,1.61)
    limits=[a,a,b]*r+[(-2.1,2.1)]*(len(p)-3*r)
    if kind.startswith("layer"):
        for j in range(int(kind[5:])):
            limits[3*r+j]=((.401-base)/.12,(.892-base)/.12)
    if kind=="lens":
        limits[3*r]=(-2.45,2.45)
    v=np.clip(p,*np.array(limits).T)
    return v,limits


def cost(p,x,base,layer,mode,n,count,kind,strength,blur,whitener=None,final=False):
    r=count*3
    q=p[:r].reshape(-1,3)
    u,d=U.emit(q,n,layer)
    c,b=U.field(n,p[r:],base,layer,kind,blur)
    grid=I.plan(mode)
    cut=18 if layer else 13
    m=int(np.ceil(n/20*(1.03 if layer else 1.69)/.52))
    val,a=P.march(u,c,m,cut,grid,True)
    diff=val[:75]-x
    energy=x@x+1.e-10
    # Normalize by measured energy, never by the hidden field.
    if whitener is not None:
        w=whitener
        dirn=w@diff/(x@(w@x)+1.e-10)
    else:
        dirn=diff/energy
    loss=diff@dirn
    extra=p[r:]
    # Keep the global pedestal and relative medium variation distinct.
    penalty=extra@extra
    if final:
        strip=readout(a,n,m,cut)
        if not np.allclose(val[75:],strip[V.A.CORE],atol=1.e-9):
            raise ArithmeticError("clock mismatch")
        return np.r_[diff@diff/energy,loss,penalty,val[:75],strip]
    g,h=P.adjoint(c,m,cut,grid[:75],a,dirn)
    grad=np.r_[d(g).ravel(),b(h)+strength*extra]
    return .5*(loss+strength*penalty),grad


def optimize(x,q,base,layer,mode,kind,steps=52,n=40,strength=.0014,blur=.33,
             whitener=None,restart=None):
    startp,box=start(q,base,layer,kind,n)
    if restart is not None:
        if len(restart)!=len(startp):
            raise ValueError("different model")
        startp=restart
    scale=np.ones_like(startp)
    scale[2:3*len(q):3]=.345
    args=(x,base,layer,mode,n,len(q),kind,strength,blur,whitener)
    def obj(y):
        value,g=cost(y*scale,*args)
        return value,g*scale
    fit=minimize(obj,startp/scale,method="L-BFGS-B",jac=True,bounds=np.asarray(box)/scale[:,None],
                 options=dict(maxiter=steps,maxfun=steps*2,ftol=1.e-10,gtol=1.e-6))
    p=fit.x*scale
    return cost(p,*args,final=True),p,fit.nfev


def archive(work,k,n):
    # Exposed training split only, used for development.
    if n>128:
        raise ValueError("development")
    rows=[]
    for j in range(n):
        f=work/"h19"/k/"training"/f"{j}.npz"
        with np.load(f,allow_pickle=False)as z:
            rows.append(z["scalar"].astype(float))
    return np.stack(rows)


def development(work,m,n):
    rows=[]
    a,b,c=I.plan(m)[:75].T
    for k in ("Wave-Layer","Wave-Gauss"):
        y=archive(work,k,n)
        x=y[:,c-3,a,b]
        r=np.diff(y[:,-5:,8:12,5:15],axis=1).reshape(n,-1)
        rows.append((x,r))
    return [np.concatenate(v)for v in zip(*rows)]


def trial(x,mode,root,configs):
    t0=time.process_time()
    bank=V.fit_priors(root,mode)
    pr=H.prior(x,bank)
    del bank
    candidates=[]
    for layer in (True,False):
        p,sp,cost,ll=I.proposals(x,mode,layer,eps=.12)
        k=(cost[:,:,1:]+.05*np.arange(4)).argmin(2)+2
        candidates.append((p,sp,k,ll))
    u=np.stack([a[-1]for a in candidates],1)
    s=(u-u.max(2,keepdims=True))/3.5+np.log(H.M.responsibility(pr/2.5).clip(.02))[:,:,None]
    ix=(-s.reshape(len(x),-1)).argsort(1)[:,:6]
    print("starts",round(time.process_time()-t0,3),flush=True)
    out=[]
    for a,row in enumerate(ix):
        raw=[]
        for l,id in enumerate(row):
            h,j=divmod(int(id),10)
            p,sp,k,ll=candidates[h]
            q=p[a,j,:k[a,j]]
            z=[]
            for family,reg,steps in configs:
                kind="old" if family=="old" else ("layer"+str(3+l%4) if h==0 else "lens")
                y,t,nf=optimize(x[a],q,sp[j],h==0,mode,kind,steps=steps,strength=reg)
                z.append(np.r_[int(h),int(j),s[a,h,j],nf,y])
            raw.append(np.stack(z))
        out.append(np.stack(raw))
        if (a+1)%8==0:
            print(a+1,round(time.process_time()-t0,3),flush=True)
    return np.stack(out)


def evaluate(v,y,configs):
    r=y[:,V.A.CORE]
    risk=np.sqrt(np.mean(r*r,axis=1)).mean()
    def show(p):
        return round(100*(1-np.sqrt(np.mean((p-r)**2,axis=1)).mean()/risk),3)
    for k,(name,s,steps) in enumerate(configs):
        u=v[:,:,k]
        p=u[:,:,82:][:,:,V.A.CORE]
        d=u[:,:,4]+s*u[:,:,6]-.006*u[:,:,2]
        w=H.M.responsibility(-d/.042)
        print(name,len(u),s,steps,"outer",round(u[:,:,4].min(1).mean(),4),"oriented",
              *[show(q)for q in [p.mean(1),p[np.arange(len(p)),d.argmin(1)],
              (p*w[:,:,None]).sum(1),p[np.arange(len(p))[:,None],d.argsort(1)[:,:2]].mean(1)]],
              flush=True)


def dev(work,root,out,m,n):
    x,y=development(work,m,n)
    configs=[("old",.0015,52),("shaped",.0015,52),("shaped",.00035,72)]
    v=trial(x,m,root,configs)
    f=out/"explore"/f"shape_{m}_{n}.npz"
    f.parent.mkdir(exist_ok=True)
    np.savez(f,v=v,x=x,y=y)
    for j in range(2):
        evaluate(v[j*n:j*n+n],y[j*n:j*n+n],configs)


if __name__=="__main__":
    dev(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],int(sys.argv[5]))
