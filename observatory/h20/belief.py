"""What is a reading worth for the internal *vector*?

The score projects the conditional update onto scalar polynomials. For the
untempered Student mixture, every prefix of the projection gives a lower bound
on the one-step conditional squared-error reduction, in the assumed model.
"""
from dataclasses import dataclass
import numpy as np
from .stream import D,N,Y,PILOT,BUDGET,PLANS,IDS,Stream

def total(w,v):
    return np.einsum('bk,bk...->b...',w,v)

def soft(a):
    p=np.exp(a-a.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)

@dataclass
class State:
    p: np.ndarray
    mean: np.ndarray
    cov: np.ndarray
    df: int
    available: np.ndarray
    def point(self):return total(self.p,self.mean[:,:,N:])
    def moments(self):
        # Conditional mean and total variance of each hidden scalar.
        y=self.mean[:,:,N:]
        a=self.point()
        var=np.diagonal(self.cov[:,:,N:,N:],axis1=2,axis2=3)
        return a,total(self.p,var+(y-a[:,None,:])**2)

def scores(s,order=2):
    """Joint gain via a conditional polynomial regressor of one innovation."""
    if order not in (1,2,3):raise ValueError("degree")
    p=s.p
    var=np.diagonal(s.cov[:,:,:N,:N],axis1=2,axis2=3)
    cross=s.cov[:,:,:N,N:]
    ext=s.mean[:,:,:N]
    dm=ext-total(p,ext)[:,None,:]
    dy=s.mean[:,:,N:]-s.point()[:,None,:]
    def outside(weight):
        return np.einsum("bk,bki,bkj->bij",p,weight,dy,optimize=True)
    h=dm*dm
    m2=total(p,var+h)
    v=np.where(s.available,m2,1.)
    if np.any(v<=0):raise ValueError("nonpositive innovation")
    b1=total(p,cross)+outside(dm)
    gain1=(b1*b1).sum(-1)/v
    oracle=total(p,(cross*cross).sum(-1)/np.where(s.available[:,None,:],var,1.))
    base={"var":m2,"known":oracle,"linear":gain1}
    if order==1:return base
    if s.df<=4:raise ValueError("fourth moment")
    q=(s.df-2.)/(s.df-4.)
    m3=total(p,dm*(h+3*var))
    m4=total(p,h*h+6*h*var+3*q*var**2)
    b2=outside(h+var)+2*np.einsum("bk,bki,bkij->bij",p,dm,cross,optimize=True)
    # Remove projections on the constant and first-order response.
    alpha=m3/v
    d2=m4-v*v-alpha*m3
    d2=np.maximum(d2,1e-12*v*v)
    r=b2-alpha[...,None]*b1
    gain2=gain1+(r*r).sum(-1)/d2
    base["quadratic"]=gain2
    if order==2:return base
    if s.df<=6:raise ValueError("sixth moment")
    q6=q*(s.df-2.)/(s.df-6.)
    m5=total(p,dm*(h*h+10*h*var+15*q*var**2))
    m6=total(p,h**3+15*h*h*var+45*q*h*var**2+15*q6*var**3)
    b3=outside(dm*(h+3*var))+3*np.einsum("bk,bki,bkij->bij",p,h+q*var,cross,optimize=True)
    beta=m4/v
    aux=m5-m3*v-alpha*m4
    gamma=aux/d2
    d3=m6-m3*m3-beta*m4-gamma*aux
    d3=np.maximum(d3,1e-12*v**3)
    e=b3-beta[...,None]*b1-gamma[...,None]*r
    base["cubic"]=gain2+(e*e).sum(-1)/d3
    return base


def condition(cov,obs,pilot):
    # Shared observation geometry. Update all samples at once per component.
    a=cov[:,obs,:]
    l=np.linalg.cholesky(a[:,:,obs])
    tr=np.linalg.solve(l,a)
    z=np.linalg.solve(l,np.broadcast_to(pilot.T,(len(l),len(obs),len(pilot))))
    scale=np.einsum("bji,bji->ib",z,z)
    det=2*np.log(np.diagonal(l,axis1=-2,axis2=-1)).sum(1)
    residual=cov-np.einsum("kij,kih->kjh",tr,tr)
    mean=np.einsum("kib,kij->bkj",z,tr,optimize=True)
    return mean,residual,scale,det

class Filter:
    def __init__(self,bank,stream,temp=1.):
        cov,pi=bank
        self.temp=temp
        self.lp=np.log(pi)
        self.anchor=stream.step(0).astype("f8")
        u=np.column_stack([stream.step(i) for i in range(1,PILOT)])-self.anchor[:,None]
        self.mean,c,q,det=condition(cov,np.arange(1,PILOT),u)
        self.C=np.broadcast_to(c,(len(u),*c.shape)).copy()
        self.q=q+1e-36
        self.ld=np.broadcast_to(det,self.q.shape).copy()
        self.available=~stream.used.copy()
        self.t=PILOT-1
        self.row=np.arange(len(u))[:,None]
        self.k=np.arange(len(pi))[None,:]

    def state(self):
        s=self.q/(self.t-2)
        p=soft(self.lp-.5*(self.ld+self.t*np.log(self.q))/self.temp)
        return State(p,self.mean,self.C*s[:,:,None,None],self.t,self.available)

    def step(self,index,response):
        jj=self.row,self.k,index[:,None]
        if not np.all(self.available[self.row[:,0],index]):raise ValueError("mask")
        a=self.C[jj]
        v=a[jj]
        if v.min()<=0:raise ValueError("singular")
        z=response.astype("f8")-self.anchor
        e=z[:,None]-self.mean[jj]
        self.mean+=a*(e/v)[:,:,None]
        self.q+=e*e/v
        self.ld+=np.log(v)
        self.C-=(a/v[:,:,None])[:,:,:,None]*a[:,:,None,:]
        self.available[self.row[:,0],index]=False
        self.t+=1


def predict(bank,x,rule="cubic",temp=1.,schedules=None,diagnose=False):
    s=Stream(x)
    f=Filter(bank,s,temp)
    if rule in IDS:schedules=np.broadcast_to(IDS[rule],(s.batch,BUDGET))
    if schedules is not None:
        if schedules.shape!=(s.batch,BUDGET)or (schedules[:,:PILOT]!=np.arange(PILOT)).any():
            raise ValueError("schedule")
    before=f.state().moments()
    trace=[]
    for j in range(PILOT,BUDGET):
        if schedules is not None:index=schedules[:,j]
        else:
            st=f.state()
            result=scores(st,{"cubic":3,"quadratic":2}.get(rule,1))
            v=result[rule]
            index=np.argmax(np.where(st.available,v,-np.inf),axis=1)
            if diagnose:
                trace.append(np.stack([a[np.arange(s.batch),index]for a in result.values()],1))
            del st
        value=s.step(index)
        f.step(index,value)
    st=f.state()
    out,var=st.moments()
    rec=dict(mean=out,var=var,post=st.p,initial=before[0],unseen=before[1],order=s.receipt())
    if trace:rec.update(trace=np.stack(trace,1))
    for a in rec.values():
        if not np.isfinite(a).all():raise ValueError("non-finite")
    return rec

def evaluate(bank,x,rule="cubic",temp=1.,schedules=None,diagnose=False,batch=16):
    if rule in IDS and schedules is None and not diagnose:return fixed(bank,x,rule,temp)
    if rule=="random"and schedules is None:
        design=np.random.default_rng(331).random((len(x),N-PILOT))
        schedules=np.column_stack((np.tile(np.arange(PILOT),(len(x),1)),
                                PILOT+design.argsort(1)[:,:BUDGET-PILOT]))
    records=[]
    for j in range(0,len(x),batch):
        i=slice(j,j+batch)
        r=predict(bank,x[i],rule,temp,None if schedules is None else schedules[i],diagnose)
        records.append(r)
    return {k:np.concatenate([r[k]for r in records])for k in r}


def fixed(bank,x,rule,temp=1.):
    cov,pi=bank
    obs=IDS[rule]
    result={}
    for m,keys in ((PILOT,("initial","unseen")),(BUDGET,("mean","var"))):
        t=m-1
        q=obs[1:m]
        # The only values referenced are the selected indices and the anchor.
        z=x[:,q].astype(np.float64)-x[:,:1]
        mean,res,s,det=condition(cov,q,z)
        scale=(s+1e-36)/(t-2)
        p=soft(np.log(pi)-.5*(det+t*np.log(s+1e-36))/temp)
        d=mean[:,:,N:]
        point=total(p,d)
        var=np.diagonal(res[:,N:,N:],axis1=1,axis2=2)
        result[keys[0]]=point
        result[keys[1]]=total(p,var[None]*scale[:,:,None]+(d-point[:,None,:])**2)
    result.update(post=p,order=np.broadcast_to(obs,(len(x),BUDGET)))
    return result
