"""Delete exterior observations at the actual exclusion distance.

The only signal admitted is a single 75-measurement query plus the 4060
history. Estimate evolution from cross-time predictive mass of moving
increments. Keep the conditional alternatives and predictive tests separate.
"""
from functools import lru_cache
import numpy as np
import torch
from . import layout74 as l,shell75 as s,sector80 as geo,network80 as net
from .passage import difference,factor
from .design80 import ctr,rms

EPS=1.e-60
D=torch.double
DIST=(.85,1.5,2.5,4.,6.4,10.,16.,25.,40.,64.)
MODE=("Moving","Unscreened","NoHistory","Stationary","ReverseHistory","EqualSigns",
      "OnlyMotion","OnlyPast","WeakPast","ShortLag","LongLag","Reversed","Zero",
      "Selected","Uniform","HistoryChoice","Corrected","Pooled","Rate","GuardSpatial")
INFO=("risk","stationary","gain","cosine","score","fold","conflict","signal",
      "predictable","velocity","transport","diffuse","order","agreement","risk0","support")


def sides(g):
    xy=s.sensor(g,0)[0]+.5
    result=[]
    for side in geo.blocks(g):
        ids=side[np.argsort(np.abs(xy[side]).sum(1),kind="stable")[:4]]
        dist=np.abs(xy[:,None]-xy[ids]).max(-1).min(-1)
        train=np.nonzero(dist>=g)[0]
        assert len(train)>=16 and np.all(dist[train]>=g)
        assert len(set(train)&set(ids))==0
        result.append((train,ids))
    return result


def hypotheses():
    # v is measured in correlation lengths per stored tick.
    for length in DIST:
        for noise in (.000025,.012):
            for shape in (0,1):
                for decay in (.025,.32):
                    yield length,noise,shape,decay,0.,0.,0.,0.
                    for k in range(4):
                        phi=np.pi*k/4.
                        for v in (.065,.29,.90):
                            if length*v>14.:continue
                            yield length,noise,shape,decay,v*np.cos(phi),v*np.sin(phi),v,phi


def covariance(k,coords,lag):
    # Deformation of a valid space-time covariance by (r,t)->(r-vt,t).
    ell,_,kind,diff,u,v,*_=k.T[:,:,None]
    x=coords[:,0][None]/ell-u*lag[None]
    y=coords[:,1][None]/ell-v*lag[None]
    ds=(x[:,:,None]-x[:,None,:])**2+(y[:,:,None]-y[:,None,:])**2
    dt=(lag[:,None]-lag)**2
    r=np.sqrt(3.*ds)
    decay=np.exp(-.5*diff[:,:,None]**2*dt)
    return np.where(kind[:,:,None]==0,np.exp(-.5*ds),(1.+r)*np.exp(-r))*decay


def case(g,obs,query,history=0):
    xy=s.sensor(g,0)[0]+.5
    if history:
        a=b=obs
        x=np.vstack((xy[a],xy[b]))
        d=np.repeat([0.,-float(history)],[len(a),len(b)])
        M=np.kron(np.eye(2),difference(len(a)))
        return x,d,M,len(M),None
    b=obs[obs<9]
    u=xy[query]if query is not None else np.asarray(l.CORE)+.5
    x=np.vstack((xy[obs],xy[b],u))
    d=np.repeat([0.,-1.,0.],[len(obs),len(b),len(u)])
    n=len(obs)+len(b)-2
    M=np.zeros((n+len(u),len(x)))
    M[:len(obs)-1,:len(obs)]=difference(len(obs))
    M[len(obs)-1:n,len(obs):len(obs)+len(b)]=difference(len(b))
    M[n:,-len(u):]=np.eye(len(u))-1./len(u)
    return x,d,M,n,b


def operators(g,params,obs,query=None,history=0):
    pos,dt,M,n,b=case(g,obs,query,history)
    z=[]
    for j in range(0,len(params),96):
        block=params[j:j+96]
        C=covariance(block,pos,dt)
        K=M@C@M.T
        K[:,np.arange(n),np.arange(n)]+=block[:,1,None]
        P,L,T,V=factor(K,n)
        A=P.transpose(0,2,1)@P
        proj=M[:n,:len(pos)if history else len(obs)+len(b)]
        z.append((A,L,T,np.trace(V,axis1=-2,axis2=-1)/max(V.shape[-1],1)))
    P,L,T,E=map(np.concatenate,zip(*z))
    return P,L,T,E,proj


def qf(x,P):
    n=x.shape[-1]
    scale=x.square().sum(-1,True)
    a=x/scale.clamp_min(EPS).sqrt()
    e=(a[...,None]*a[...,None,:]).flatten(-2)@P
    return e.clamp_min(EPS),scale


def profile(x,P,det):
    q,mag=qf(x,P)
    value=-.5*(det+x.size(-1)*q.log())
    delta=value-value.amax(-1,True)
    return torch.where(mag>EPS,delta,0.),q*mag/(x.size(-1)-2.)




class Library:
    def __init__(self,g,device):
        self.g=g
        self.device=device
        self.param=np.asarray(list(hypotheses()))
        reverse=self.param.copy()
        reverse[:,4:6]*=-1.
        self.param=np.concatenate((self.param,reverse))
        k=len(self.param)
        self.flip=torch.arange(k,device=device).roll(k//2)
        def tensor(x):return torch.as_tensor(np.ascontiguousarray(x),dtype=D,device=device)
        self.par=tensor(self.param)
        self.speed=self.par[:,6]
        self.moving=self.speed>0
        den=self.moving.double().sum()
        self.base=torch.where(self.moving,-den.log(),-(k-den).log())
        self.lags={}
        self.passive=self.base.masked_fill(self.moving,-torch.inf)
        self.flow=self.base.masked_fill(~self.moving,-torch.inf)
        ids=np.arange(33)
        self.fold=[]
        def convert(a):
            P,L,T,E,chart=a
            return (tensor(P.reshape(k,-1).T),tensor(L),
                    tensor(T.transpose(2,0,1).reshape(T.shape[-1],-1)),
                    tensor(E.clip(min=0.)),tensor(chart.T))
        for lag in (5,10):
            self.lags[lag]=convert(operators(g,self.param,ids,history=lag))
        for v,w in [(ids,None),*sides(g)]:
            self.fold.append((v,v[v<9],w,*convert(operators(g,self.param,v,w))))
        self.direction=tensor(self.param[:,4:6])
        self.xy=tensor(s.sensor(g,0)[0]+.5)
        self.size=k
        self.span=g+1.5
        assert k>200

    def history(self,h):
        lo,hi,_,_,_=net.keys(self.g,h.device)
        y=h[:,hi[:,:33]].double()-h[:,lo[:,:33]].double()
        y=ctr(y).unflatten(1,(4,5))
        past=[]
        for dt,(P,L,_,_,C)in self.lags.items():
            d=dt//5
            x=y[:,:,d:].flatten(1,2)
            v=y[:,:,:-d].flatten(1,2)
            f,_=profile(torch.cat((x,v),-1)@C,P,L)
            # Reversing the lag direction exchanges motion partners.
            # Fit in each corner, not across spatially separated means.
            past.append(f.clamp_min(-125.).mean(1))
        return past

    def predict(self,h,q):
        _,_,_,lo,hi=net.keys(self.g,h.device)
        v=q[...,hi].double()-q[...,lo].double()
        old=q[...,lo[:9]].double()-q[...,:9].double()
        a,b=self.history(h)
        prior=.42*a+.21*b
        unit=rms(ctr(v))+.01*rms(ctr(old))
        def use(ids):
            main,extra,z,P,L,T,E,C=self.fold[ids]
            d=v[...,main]
            p=old[...,extra]
            obs=torch.cat((ctr(d),ctr(p)),-1)@C
            ll,chi=profile(obs,P,L)
            # Point estimates for all alternatives, pooling sign only
            # after forming the matched orientation alternatives.
            F=.78*ll+self.base
            G=prior[:,None]
            h=F+G
            logits=torch.stack((h,F,.78*ll+self.passive+G,
                F+G[...,self.flip],F+.5*(G+G[...,self.flip]),
                .78*ll+self.flow+G,self.base+G+0.*ll,F+.085*G,
                F+.63*a[:,None],F+.63*b[:,None]),-2)
            w=logits.softmax(-1)
            y=(obs@T).unflatten(-1,(self.size,4 if ids else 16))
            z0=w@y
            reverse=w[:,:,0:1]@y[:,:,self.flip]
            zero=torch.zeros_like(reverse)
            est=ctr(torch.cat((z0,reverse,zero),-2))
            return est,w[...,0,:],chi,y
        tests=[]
        targets=[]
        for k in range(1,5):
            out=use(k)[0]
            dest=self.fold[k][2]
            tests.append(out)
            targets.append(ctr(v[...,dest]))
        test=torch.stack(tests,2)
        target=torch.stack(targets,2)
        # Conditional on packet, four blocked tests in physical units.
        # No selected proposal uses an unavailable internal response.
        e=rms(test-target[...,None,:])
        ref=rms(target)
        scale=ref.mean(2)+.025*unit
        ratio=(e.mean(2)+.025*unit[...,None])/scale[...,None]
        r0,r1,rs,rr=ratio[...,:4].unbind(-1)
        prior0=unit.new_tensor([.25,.22,.18,.04,.04,.04,.02,.04,.04,.04,.02,.07])
        z=(-6.*(ratio+.04).log()+prior0.log()).softmax(-1)
        est,w,chi,y=use(0)
        active=est[:,:,0]
        avg=(z[...,None]*est).sum(2)
        choice=est.gather(2,ratio.argmin(-1)[...,None,None].expand(-1,-1,1,16)).squeeze(2)
        power=((test[...,0,:]**2).mean((2,3)))
        corr=(test[...,0,:]*target).mean((2,3))
        total=target.square().mean((2,3))
        energy=power/(power+total+.0001*unit.square()+EPS)
        ident=corr/(power*total+(.0001*unit.square()).square()+1.e-120).sqrt()
        confidence=(.5+(1.-r0)/.36).clamp(0.,1.)
        # Reliability of an estimated center vector after allowing all
        # sampled propagation laws with their own predicted variability.
        alt=rms(y-active[:,:,None]).square()
        spread=(w*(alt+chi*self.fold[0][6])).sum(-1)
        mass=rms(active).square()
        risk=mass/(mass+spread)
        shift=(confidence+.2).clamp_max(1.)*(.49+.51*risk)
        pred=avg*shift[...,None]
        direction=w@self.direction
        speed=(w@self.speed)
        stable=direction.norm(dim=-1)/(speed+.0001)
        motion=(w@self.moving.double())
        gap=rs-r0
        cfactor=corr/(power+.075*total+.0001*unit.square()+EPS)
        cfactor=cfactor.clamp(-.35,1.5)
        raw=torch.stack((pred,*est.unbind(2),choice,est.mean(2),
                  torch.where((r0<r1)[...,None],active,est[:,:,1]),
                  cfactor[...,None]*active,avg,active*(.25+.75*risk[...,None]),
                  est[:,:,2]*(.2+.8*confidence[...,None])),2)
        ans=ctr(raw)*(1.6*unit[...,None]/rms(ctr(raw))).clamp_max(1.)[...,None]
        diagnostics=torch.stack((r0,rs,gap,ident,(z*ratio).sum(-1),confidence,
              rr-r0,energy,risk,speed,motion,1.-motion,stable,(r1-r0),r1,shift),-1)
        assert ans.shape[2:]==(len(MODE),16) and diagnostics.shape[-1]==len(INFO)
        assert ans.isfinite().all() and diagnostics.isfinite().all()
        return ans,diagnostics,test,target


@lru_cache(None)
def bank(g,device):return Library(g,device)


def apply(h,q,g,batch=32):
    lib=bank(g,h.device)
    return tuple(map(torch.cat,zip(*(lib.predict(x,y)for x,y in zip(h.split(batch),q.split(batch))))))
