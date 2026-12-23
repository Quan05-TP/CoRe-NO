"""Which conditional increment directions generalize beyond a simulated medium?

Fit an observable conditional density model and a robust set of *signed*
reconstructions for each training generator. Alongside standard targets,
fit several slice-relative directions jointly. Send every component through
a single out-of-fit bound calibration. Never use deployment identifiers.
"""
from pathlib import Path
import sys,math,time,json
import numpy as np
from . import bank as B

def lower(a):return np.maximum(a,1.e-20)
def sm(a):
    v=np.exp(a-a.max(1,keepdims=True))
    return v/v.sum(1,keepdims=True)

def whiten(K):
    a=np.eye(len(K))
    # Work on the mean-free subspace even with the ridge.
    H=np.linalg.qr(a[:,:-1]-a[:,-1:])[0]
    w,v=np.linalg.eigh(H.T@K@H)
    return w,H@v

def bank(groups,reg=.003):
    slope=[]
    prec=[]
    det=[]
    ratio=[]
    for x in groups:
        z,y,s=B.split(x)
        t=B.rms(y)
        a=B.rms(z[:,:8]-z[:,8:16])
        gy=np.log((t+.0003*s)/(s*(a+.005))).clip(-4,4)
        rate=np.log(a+.005)
        ratio.append(np.r_[gy.mean(),rate.mean(),rate.std(),gy.std()])
        D=t.clip(1.e-10)
        step=s*(a+.005)
        # Standard, sign, relative, two robust weighted directions.
        w=np.column_stack((1/s,1/D,1/step,1/(t+.35*step),1/(t+.05*s)))
        q=(y[:,None,:]*w[:,:,None]).clip(-5,5)
        U=z.T@z/len(z)
        V=z.T@q.reshape(len(q),-1)/len(z)
        h,o=whiten(U)
        l=h+reg
        K=(o/l[None,:])@o.T
        slope.append((K@V).reshape(75,-1,16))
        prec.append(K)
        det.append(np.log(l).sum())
    return tuple(map(np.stack,(prec,det,slope,ratio)))

def predict(z,s,ops):
    k,det,q,t=ops
    e=np.maximum(np.einsum("lnj,nj->nl",z@k,z)/74,1.e-10)
    ll=-.5*(det[None]+74*np.log(e))
    p=B.rms(z[:,:8]-z[:,8:16])+.005
    rate=np.log(p)
    shape=((rate[:,None]-t[:,1])/t[:,2].clip(.1))**2
    score=np.einsum('ni,liar->nlar',z,q,optimize=True)
    gain=np.exp(t[:,0])
    scales=np.stack([np.ones_like(ll),p[:,None]*gain,np.broadcast_to(p[:,None],ll.shape),
        p[:,None]*(gain+.35),p[:,None]*gain+.05],axis=-1)
    fields=score*(scales*s[:,None,None])[...,None]
    return fields,ll,shape

def average(x,p):
    return np.einsum('nk,nkaj->naj',p,x)

def design(z,ll,shape):
    nn=ll.shape[1]
    return {"pooled":np.ones_like(ll)/nn,"rate":sm(-.5*shape),
            "likelihood":sm(ll*.10),"hybrid":sm(ll*.13-.5*shape),
            "tempered":sm(ll*.36),"saturated":sm(ll)}

def optimize(x,y,max_iter=30):
    # Best constant nonnegative multiplier on calibration examples only.
    lo=np.zeros(x.shape[1])
    hi=lo+3.
    sq=(x*x).mean(-1)
    cross=(x*y[:,None]).mean(-1)
    d=(y*y).mean(-1)[:,None]
    for _ in range(max_iter):
        g=(lo+hi)/2.
        v=((g*sq-cross)/np.sqrt((g*g*sq-2*g*cross+d).clip(1.e-28))).mean(0)
        lo=np.where(v<0,g,lo)
        hi=np.where(v>=0,g,hi)
    return (hi+lo)/2.

def candidates(x,ops):
    z,y,s=B.split(x)
    f,ll,h=predict(z,s,ops)
    labels=[]
    values=[]
    for k,p in design(z,ll,h).items():
        a=average(f,p)
        labels.extend([k+"."+l for l in ("raw","signed","local","weighted","robust")])
        values.append(a)
    return np.concatenate(values,1),ll,labels

def run(root):
    start=time.time()
    train=B.rows(root,"fit")
    cal=B.rows(root,"cal")
    hist=B.dev(root)
    rows={}
    for mode in B.MODES:
        take=lambda q:B.select(q,mode)
        ops=bank([take(x)for x in train])
        # Equal source count, no validation rows.
        n=min(map(len,cal))
        x=np.vstack([take(q[np.linspace(0,len(q)-1,n,dtype=int)])for q in cal])
        a,ll,labels=candidates(x,ops)
        s=B.rms(x[:,-16:])+.25*x[:,:75].std(-1)+1.e-9
        gamma=optimize(a/s[:,None,None],x[:,-16:]/s[:,None])
        records={}
        for k,q in hist.items():
            w=take(q)
            y=w[:,-16:].astype("f8")
            a,ll,labels=candidates(w,ops)
            outcomes={name:B.status(y,p)for name,p in zip(labels,(a*gamma[None,:,None]).transpose(1,0,2))}
            records[k]=dict(scores=outcomes,mixture=sm(ll*.13).mean(0).tolist(),
                            maximum=sm(ll*.13).max(1).mean())
            st=sorted(outcomes,key=lambda t:-outcomes[t]["gain"])
            desc=lambda i:"%s=%.2f/%.2f"%(i,outcomes[i]["gain"],outcomes[i]["positive"])
            print(mode,k,*(desc(v)for v in ('pooled.raw','hybrid.raw','hybrid.signed','hybrid.robust',st[0])),
                  'match',np.argmax(records[k]['mixture']),round(records[k]["maximum"],3),flush=True)
        rows[mode]=dict(gamma=dict(zip(labels,gamma)),records=records)
    print("seconds",round(time.time()-start,3),flush=True)
    return rows

if __name__=="__main__":
    res=run(Path(sys.argv[1]))
    with open(sys.argv[2],"x",encoding="utf8")as g:json.dump(res,g,indent=1,allow_nan=False)
