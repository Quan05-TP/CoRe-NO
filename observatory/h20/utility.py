"""Two-decision acquisition via paired counterfactual RMSE, disjoint folds.

Fit the last action on 'design'. Carry out that action for EVERY possible
first action on 'cal' and regress the eight realized utilities there.
Never choose the second action with access to that example's target.
"""
import numpy as np
from . import packets as P,stream as S,belief
K=P.K
GRID=np.array(S.GRID)

def rms(q):return np.sqrt((q*q).mean(-1))

def summaries(obs):
    g=GRID[obs]
    idx,jdx=np.triu_indices(len(obs),1)
    d=g[idx]-g[jdx]
    side=np.argmin(np.column_stack([g[:,:2],19-g[:,:2]]),axis=1)
    lag=np.abs(d[:,2])
    r2=(d[:,:2]**2).sum(1)
    for test in [r2==0,r2==1,(r2>1)&(r2<=9),r2>81]:
        for t in [lag==0,lag==1,(lag>=2)&(lag<=4),lag>4]:
            valid=test&t
            if valid.sum()>=2:yield idx[valid],jdx[valid]
    for kind in (0,1):
        for keep in (r2==0,r2==1,r2>81):
            for t in (lag==0,lag==1):
                ix=(side[idx]%2==kind)&(side[jdx]%2==kind)&keep&t
                if ix.sum()>=2:yield idx[ix],jdx[ix]

def features(x,obs,bank=None,temp=3.,view="all"):
    w=x[:,obs].astype("f8")
    if not np.isfinite(w).all():raise ValueError("unavailable observation")
    s=w.std(1).clip(1.e-12)
    z=(w-w.mean(1,keepdims=True))/s[:,None]
    slow=z[:,:8]+z[:,8:16]
    diff=z[:,:8]-z[:,8:16]
    eps=1.e-6
    log=lambda t:np.log(t+eps)
    a=[log(rms(diff)),log(rms(slow)),(slow*diff).mean(1)/(rms(slow)*rms(diff)+eps),
       log(rms(diff[:,:4])),log(rms(diff[:,4:])),log(np.abs(z).mean(1)),
       log(np.abs(z).max(1)),np.abs(z.mean(1)-np.median(z,axis=1))]
    for i,j in summaries(obs):a.append(log(rms(z[:,i]-z[:,j])))
    q=np.column_stack(a)
    if view=="speed":return q[:,:5]
    if bank is not None:
        if obs[0]!=0:raise ValueError("anchor")
        cov,pi=bank
        m,_,b,d=belief.condition(cov,obs[1:],z[:,1:]-z[:,:1])
        lp=np.log(pi)-.5*(d[None]+(len(obs)-1)*np.log(b+1.e-24))/temp
        p=belief.soft(lp)
        gap=lp-lp.max(1,keepdims=True)
        extra=np.column_stack((p,np.maximum(-12,gap),np.log(b+1.e-8),
                              np.log(rms(m[:,:,S.N:])+1.e-4)))
        if view=="posterior":return extra
        if view=="all":q=np.column_stack((q,extra))
    return q

def weights(sizes):
    w=np.repeat(1./np.asarray(sizes),sizes)
    return w/w.mean()

def advantages(data,pred):
    # Changes between arms are in the SAME units on each trajectory.
    x,y=data[:,:S.N],data[:,S.N:]
    gain=rms(y)[:,None]-rms(pred-y[:,None])
    q=x[:,P.SHARED]
    den=(.25*q.std(1)+rms(y)+1.e-8)
    v=np.clip(gain/den[:,None],-1.5,1.)
    if not np.isfinite(v).all():raise ValueError("target")
    return v.reshape(-1,K,K)

class LeastSquares:
    def __init__(self,x,y,w,reg=.12,hidden=0,seed=224):
        self.mu=np.average(x,0,w)
        self.sd=np.average((x-self.mu)**2,0,w).clip(1.e-6)**.5
        self.w=None
        if hidden:
            g=np.random.default_rng(seed)
            self.w=g.standard_normal((x.shape[1],hidden))/np.sqrt(x.shape[1])
            self.b=g.uniform(-1.,1.,hidden)
        f=self.map(x)
        self.adjust=np.average(f,axis=0,weights=w)
        self.bias=np.average(y,axis=0,weights=w)
        z=f-self.adjust
        lhs=z.T*w
        self.coef=np.linalg.solve(lhs@z+reg*w.sum()*np.eye(z.shape[1]),lhs@(y-self.bias))
    def map(self,x):
        z=((x-self.mu)/self.sd).clip(-5.,5.)
        if self.w is None:return z
        return np.column_stack((z,np.tanh(z@self.w+self.b)))
    def predict(self,x):return (self.map(x)-self.adjust)@self.coef+self.bias

def prefix(i):return np.r_[P.SHARED,P.A[i]]

class Value:
    def __init__(self,bank,reg=.25,hidden=0,view="all",temp=3.,seed=223):
        self.bank=bank
        self.view=view
        self.temp=temp
        self.args=dict(reg=reg,hidden=hidden,seed=seed)
    def encode(self,x,obs):return features(x,obs,self.bank,self.temp,self.view)
    def fit(self,design,cal,rule="adapt"):
        x,y,w=design
        z,v,u=cal
        self.last=[]
        next_value=[]
        for i in range(K):
            q=prefix(i)
            g=y[:,i,:]
            f=self.encode(x,q)
            model=LeastSquares(f,g-g.mean(1,keepdims=True),w,**self.args)
            self.last.append(model)
            # Cal labels enter the first-stage targets only AFTER acquisition.
            p=model.predict(self.encode(z,q))
            b=p.argmax(1)
            next_value.append(v[np.arange(len(v)),i,b])
        m=np.column_stack(next_value)
        t=self.encode(z,P.SHARED)
        self.start=LeastSquares(t,m-m.mean(1,keepdims=True),u,**self.args)
        full=v.reshape(len(v),-1)
        self.static=np.average(full,0,u).argmax()
        self.open=LeastSquares(t,full-full.mean(1,keepdims=True),u,**self.args)
        self.immediate=LeastSquares(t,v.mean(2)-v.mean((1,2))[:,None],u,**self.args)
        self.rule=rule
        return self
    def choose(self,values):
        p=self.open.predict(self.encode(values,P.SHARED))
        if self.rule=="static":return np.full(len(values),self.static)
        if self.rule=="binary":
            return np.where(p[:,0]>=p[:,K+1],0,K+1)
        return p.argmax(1)
    def first(self,values):
        if self.rule in ("open","binary","static"):return self.choose(values)//K,{}
        m=self.immediate if self.rule=="greedy"else self.start
        u=m.predict(self.encode(values,P.SHARED))
        return u.argmax(1),{"initial_value":u}
    def second(self,values,a):
        if self.rule in ("open","binary","static"):return self.choose(values)%K,{}
        q=np.zeros((len(a),K))
        for i in np.unique(a):
            k=a==i
            q[k]=self.last[i].predict(self.encode(values[k],prefix(i)))
        return q.argmax(1),{"final_value":q}
