"""Competing histories on the actual instrument footprint.

Each member defines an observed covariance and a signed cross covariance
to future increments. Fit one unknown level and integrate out overall
scale. All inputs are projected into the observed contrast space.
"""
import numpy as np
from continuum25 import intake as I


def geometry(mode):
    site=I.sites()[I.arrays()[mode]]
    grid=np.indices((4,4,10)).reshape(3,-1).T[:,[1,2,0]]+np.array([8,5,-1])
    z=grid[I.CORE]
    assert np.all(z[:,2]==2)
    return np.vstack([site,z,z-[0,0,1]]).astype(float)


def dispersion(grid,center=False):
    # Independent modes of an isotropic periodic second-order system:
    # stationary quadratures and uncertain launch phase share the basis.
    x,y,t=grid.T
    a,b=np.mgrid[-10:11,-10:11].reshape(2,-1)
    ids=(a>0)|((a==0)&(b>0))
    a,b=a[ids],b[ids]
    r=np.hypot(a,b)
    k=np.pi/10.
    if center:
        space=np.exp(1j*k*(x[:,None]*a+y[:,None]*b))
    else:
        z=np.arange(128)+.5
        w=(z[:,None]*20.//128==np.arange(20)).astype(float).T
        w/=w.sum(1,keepdims=True)
        phase=lambda f:w@np.exp(2j*np.pi*z[:,None]*f/128.)
        space=phase(a)[x.astype(int)]*phase(b)[y.astype(int)]
    for speed in (.65,1.,1.4,1.7,2.,2.3,2.7,3.4):
        for launch in (None,6,8,12,18):
            if launch is None:
                basis=space*np.exp(1j*speed*k*t[:,None]*r)
                alt=space*np.exp(-1j*speed*k*t[:,None]*r)
            else:
                basis=space*np.cos(speed*k*(t[:,None]+launch)*r)
                alt=None
            for power in (2.,5.,10.):
                d=(r*r+.25)**(-power*.5)
                d/=d.sum()
                v=(basis[:75]*d)@basis.conj().T
                if alt is not None:
                    v=.5*v+.5*(alt[:75]*d)@alt.conj().T
                yield ("periodic",speed,launch,power),v.real


def local(grid):
    # Diffuse alternatives include loss of propagation between sensors,
    # swept scalar patterns, thermal rolls and a rough unresolved field.
    dx,dy,dt=(grid[:75,None]-grid[None]).transpose(2,0,1)
    for k,(i,j) in enumerate(((dx,dy),(dy,dx))):
        for speed in (0.,.85,-.85,2.,-2.):
            for short,long,decay in ((.55,1.,.9),(1.,2.,.45),(2.,4.,.26),(3.,6.,.1)):
                v=j-speed*dt
                k0=np.exp(-.5*((i/short)**2+(v/long)**2))
                for w in (0.,.2):
                    k1=np.cos(w*np.pi*i)*np.exp(-.5*((i/6.)**2+(v/7.)**2))
                    ell=np.exp(-.5*(dt*decay)**2)
                    yield ("drift",k,speed,short,w),(.63*k0+.37*k1)*ell
    for scale in (.33,.85,1.8,3.7,8.):
        for tau in (.005,.075,.28,1.,5.):
            m=np.hypot(dx,dy)/scale
            yield ("rough",scale,tau),(1+m)*np.exp(-m-tau*np.abs(dt))


def law(label,cross,ridge):
    c=cross[:,:75]
    u=cross[:,75:91]-cross[:,91:]
    p,ld=contrast(c,ridge)
    return (*label,ridge),p,ld,p@u


def contrast(c,ridge):
    n=len(c)
    l=np.linalg.cholesky(c+ridge*np.eye(n))
    w=np.linalg.solve(l,np.eye(n))
    inv=w.T@w
    q=inv.sum(1)
    p=inv-np.outer(q,q)/q.sum()
    ld=2.*np.log(np.diag(l)).sum()+np.log(q.sum()/n)
    return p,ld


def fitted(rows):
    result=[]
    for i,z in enumerate(rows):
        a=z[:,:75]
        b=a-a.mean(1,keepdims=True)
        scale=np.sqrt(np.mean(b*b,1,keepdims=True)).clip(1.e-10)
        v=b/scale
        f=z[:,75+I.CORE]/scale
        result.append((v.T@v/len(v),v.T@f/len(v)))
    return result


def sources(moments):
    for i,(c,u) in enumerate(moments):
        for ridge in (.00005,.001,.025):
            p,ld=contrast(c,ridge)
            yield ("fitted",i,ridge),p,ld,p@u


def bank(mode,moments):
    yield from sources(moments)
    grid=geometry(mode)
    for label,g in dispersion(grid):
        for ridge in (.0000002,.0001,.01):
            yield law(label,g,ridge)
    for label,g in local(grid):
        for ridge in (.000005,.005,.08):
            yield law(label,g,ridge)


def assess(x,parts):
    a=x.astype(float)
    a-=a.mean(1,keepdims=True)
    r=np.maximum(np.mean(a*a,axis=1,keepdims=True)**.5,1.e-13)
    v=a/r
    g=np.stack([q[1]for q in parts])
    energy=np.einsum("ni,kij,nj->nk",v,g,v,optimize=True).clip(1.e-7)
    ld=np.array([q[2]for q in parts])
    evidence=-.5*(ld+74.*np.log(energy/74.))
    params=np.stack([q[3]for q in parts])
    responses=(a@params).transpose(1,0,2)
    return evidence,responses


def summarize(data,parts,path):
    labels=np.asarray([q[0][0]for q in parts])
    groups=["fitted","periodic","drift","rough"]
    cache={}
    for key,(x,t) in data.items():
        a,b=zip(*(assess(x,parts[j:j+32]) for j in range(0,len(parts),32)))
        e,p=np.concatenate(a,1),np.concatenate(b,1)
        f=np.stack([e[:,labels==k].max(1) for k in groups],1)
        z=np.stack([p[range(len(e)),np.where(labels==k)[0][e[:,labels==k].argmax(1)]] for k in groups],1)
        wins=np.bincount(f.argmax(1),minlength=len(groups))
        energy=lambda r:np.sqrt((r*r).mean(-1)).mean(0)
        score=lambda r:100.*(1.-energy(r-t[:,None])/energy(t))
        cache[key+"_ev"]=f
        cache[key+"_response"]=z
        best=score(p)
        cache[key+"_best"]=best
        print(key,np.round(np.median(f,0),1),wins,np.round(score(z),2),
              np.round(best.max(),2),parts[best.argmax()][0],flush=True)
    np.savez(path,**cache)
