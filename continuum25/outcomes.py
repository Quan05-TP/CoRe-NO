"""Design with the out-of-fit value of an innovation.

At a prefix, fit an increment using a source covariance. Assess the
increment against independent second moments after the exact same
residual operator. A pure change of geometry without an out-of-fit
benefit is not rewarded.
"""
from pathlib import Path
import numpy as np
from . import design as D, screen as S
from transfer24 import age_augment as A


def covariance(v,eps):
    a=np.asarray(v,float)
    h=a-a.mean(0)
    c=h.T@h/len(h)
    n=len(c)-16
    c[:n,:n].flat[::n+1]+=np.trace(c[:n,:n])*eps/n
    return c/np.trace(c[-16:,-16:]).clip(1.e-15)


def price(fit,hold):
    # Innovation coefficient for fitting fold a, actual gain in b.
    b=fit[:-16,-16:]/fit.diagonal()[:-16,None].clip(1.e-15)
    return ((2.*hold[:-16,-16:]-hold.diagonal()[:-16,None]*b)*b).sum(1)


def residual(a,b,j):
    # Transform b using the directions **trained on a**. This is
    # generally not the Schur complement fitted independently on b.
    if a[j,j]<=0.:
        raise ValueError("repeated direction")
    w=a[:,j]/a[j,j]
    r=b[:,j]-.5*b[j,j]*w
    # Each update is symmetric. Avoid storing a cubic Jacobian.
    a-=np.outer(w,a[j].copy())
    z=np.outer(w,r)
    b-=z
    b-=z.T


def cross(data,ridge=.025,prefix=range(16),size=75):
    # Each item is already partitioned in two independent groups.
    pairs=[]
    for left,right,weight in data:
        a,b=[covariance(q,ridge)for q in (left,right)]
        pairs.extend([(a,b.copy(),weight/2.),(b,a.copy(),weight/2.)])
    picked=[]
    for i in range(size):
        if i<len(prefix):
            k=int(prefix[i])
        else:
            merit=sum(w*price(a,b)for a,b,w in pairs)
            merit[picked]=-np.inf
            k=int(np.argmax(merit))
        if k in picked:
            raise ValueError("duplicate")
        for a,b,w in pairs:
            residual(a,b,k)
        picked.append(k)
    return np.asarray(picked)


def thermal(root,d):
    f=d/"trainpulse.npy"
    if not f.exists():
        a=np.load(root/A.LABEL/"base4096.npy",mmap_mode="r",allow_pickle=False)
        assert a.shape==(4096,4,A.D.FRAMES,20,20)
        grid=D.sites()
        tmp=f.with_suffix(".tmp.npy")
        z=np.lib.format.open_memmap(tmp,mode="w+",dtype="f4",shape=(4096,2,4,len(grid)+16))
        for start in range(0,4096,64):
            for j,h in enumerate((3,7)):
                z[start:start+64,j]=D.trajectory(a[start:start+64,:,h:h+15],grid)
        z.flush()
        del z
        tmp.replace(f)
    return np.load(f,mmap_mode="r",allow_pickle=False)


def scale(v):
    # Condition contrasts on full starts. No responses from a query.
    a=v.reshape(-1,*v.shape[-2:])
    return (a[:,1::2]-a[:,::2])*.5


def partitions(v):
    # Divide by blocks of 64, retaining background, layer and sign
    # balance across the complete shifts in the training generator.
    g=(np.arange(len(v))//64)%2
    return [v[g==j].reshape(-1,v.shape[-1]) for j in range(2)]


def history(root,out,work,b=4096):
    d=out/"explore"
    dev=S.bank(root,work)
    waves=[S.simulate(d,k,60,b)for k in (True,False)]
    old=[D.B.geometry(m)[1]for m in D.B.MODES]
    sets=dict(zip(D.B.MODES,old))
    wave=[partitions(h)for h in waves]
    sets["Cover"]=cross([(*v,.5)for v in wave],.025)
    sets["Event"]=cross([(*v,.5)for v in wave],.002)
    sets["Greedy"]=D.greedy([D.prototype(h,0.)for h in waves])[0]
    p=thermal(root,d)
    a=partitions(p[:2048])
    signed=partitions(scale(p[:2048]).reshape(2048,2,2,-1))
    sets["Pair"]=cross([(*a,.5),(*signed,.5)],.06)
    sets["Shift"]=cross([(*a,.5),(*signed,.5)],.008)
    sets["All"]=cross([(*a,.25),(*signed,.25),*((*v,.25)for v in wave)],.016)
    np.savez(d/f"cross_{b}.npz",grid=D.sites(),**sets)
    train=waves+[p[:2048].reshape(-1,p.shape[-1])]
    for m,idx in sets.items():
        D.check(D.sites()[idx])
        grid=D.sites()[idx]
        print(m,"lag",(-grid[:,2]).mean().round(2),"far",int((np.min(np.minimum(
                   grid[:,:2],19-grid[:,:2]),1)==2).sum()),flush=True)
        for reg in (.001,.025,.25):
            scores=[]
            for i,(a,t)in enumerate(zip(train,dev[:2]+[dev[-1]])):
                z=np.r_[idx,np.arange(-16,0)]
                u=np.concatenate([a[:,z],t[:,z]])
                y=t[:,-16:]
                q=D.supervised(u,len(a),.5 if i==2 else 0.,reg)
                scores.append(S.reduction(y,q))
                if i==2:
                    scores.append(S.reduction(y[1::2]-y[::2],q[1::2]-q[::2]))
            print(m,reg,*np.round(scores,3),flush=True)
