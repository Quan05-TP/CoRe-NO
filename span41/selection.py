"""Active placement in a common instrument, learned only on the design fold.

Training samples include the Jacobians of the prefix, targets and exterior
candidates. Policies at test time see geometry, 67 prefix values and a
callable supplying exactly one current sensor report at a time.
"""
from dataclasses import dataclass
import numpy as np
from threadpoolctl import threadpool_limits


K=8
LEVELS=(0.,.001,.03)


@dataclass
class Instrument:
    prefix: np.ndarray
    pos: np.ndarray

    def __post_init__(self):
        assert self.prefix.shape==(67,3) and self.pos.shape==(288,3)
        assert (self.pos[:,2]==0).all() and (self.prefix[:,2]<=0).all()
        key=np.concatenate((self.prefix,self.pos))
        assert len(set(map(tuple,key)))==len(key)
        assert np.all((key[:,:2]>=0)&(key[:,:2]<20))
        assert (np.abs(key[:,:2]-9.5).max(1)>5).all()
        self.original=set(map(tuple,self.prefix[:,:2]))
        self.new=np.array([tuple(x)not in self.original for x in self.pos[:,:2]])
        assert len(self.original)==20 and np.array_equal(~self.new,np.arange(len(self.new))<8)
        self.pairs=self.edges(self.prefix)

    def edges(self,p):
        # Differences across axes, last two available clocks and across the gap.
        w=(p[:,None]-p[None]).astype(int)
        return [np.nonzero((w==key).all(2))for key in
                [(1,0,0),(0,1,0),(0,0,1),(0,0,2),(0,11,0),(11,0,0)]]

    def features(self,x):
        # Invariant to common shift, calibrated in log units.
        u=x-x.mean(-1,keepdims=True)
        rms=lambda v:np.sqrt(np.mean(v*v,axis=-1)+1.e-18)
        scale=rms(u)
        assert min(len(i)for i,j in self.pairs)>0
        f=[np.log(rms(u[...,i]-u[...,j])/scale)for i,j in self.pairs]
        f.extend([np.log(scale),np.log(rms(u[...,:8])/scale)])
        return np.stack(f,-1)

    def spatial(self,method):
        if method=="Original":return list(range(K))
        if method=="Inner":
            # Cover four faces at two angles.
            pairs=[(a,b)for a in (4,15) for b in (7,12)]
            points=pairs+[(b,a)for a,b in pairs]
            return [int(np.flatnonzero((self.pos[:,:2]==p).all(1))[0])for p in points]
        assert method=="Spread"
        done=self.prefix[self.prefix[:,2]==0,:2].tolist()
        sites=self.pos[:,:2]
        picks=[]
        for _ in range(K):
            dist=(((sites[:,None]-np.asarray(done)[None])**2).sum(2)).min(1)
            i=int(np.argmax(dist))
            done.append(sites[i].tolist())
            picks.append(i)
        return picks


class Read:
    """No batch of unobserved candidate values is accessible to a policy."""
    def __init__(self,x):
        self._x=x
        self.queries=[]

    def __call__(self,i):
        assert len(self.queries)<K and 0<=i<288 and i not in self.queries
        self.queries.append(i)
        return float(self._x[67+i])


def whiten(a,noise):
    _,s,v=np.linalg.svd(a,full_matrices=True)
    if noise==0:
        r=int((s>1.e-11*s.max()).sum())
        return v[r:].T
    v[:len(s)]*=noise/np.hypot(s,noise)[:,None]
    return v.T


def residual(z,indices,noise):
    a=np.concatenate([z["a"],z["c"][list(indices)]])
    b=z["b"]@whiten(a,noise)
    largest=float(np.linalg.svd(b,compute_uv=False)[0])
    return np.array([np.linalg.norm(b),largest])


def compile_maps(z,noise):
    # Compress the model into cross-covariances. The blocks are held
    # separately per training linearization and normalized per instance.
    n=whiten(z["a"],noise)
    h=z["b"]@n
    c=z["c"]@n
    scale=max(np.linalg.norm(h),1.e-24)
    h=h/scale
    u=h@h.T
    v=c@h.T
    w=c@c.T
    w.flat[::len(w)+1]+=noise**2
    return u,v,w


class Planning:
    def __init__(self,training,values,noise=.001):
        self.noise=noise
        z=training[0]
        self.sensor=Instrument(z["prefix"],z["pos"])
        assert all(np.array_equal(t[k],z[k])for t in training for k in ["prefix","pos"])
        self.lib=np.stack(values)
        assert self.lib.shape==(len(training),355)
        self.stats=self.sensor.features(self.lib[:,:67])
        self.sd=self.stats.std(0).clip(.33)
        self.arrays=tuple(np.stack(a)for a in zip(*(compile_maps(t,noise)for t in training)))

    def prior(self,x):
        assert x.shape==(67,)
        d=(self.sensor.features(x)-self.stats)/self.sd
        return -.5*np.mean(np.minimum(d*d,16.),1)*2.5

    def plan(self,x,read,method,cap=8):
        assert method in ('Prior','Adaptive','Spectral','ConditionalVolume','Pooled','Volume')
        assert cap in (4,8)
        # Fixed and adaptive methods use the same sequence of matrix
        # operations. Only the likelihood weights and score vary.
        u,v,w=[m.copy() for m in self.arrays]
        logit=self.prior(x)
        seen=[]
        allowed=self.sensor.new
        adaptive=method in ("Prior","Adaptive","Spectral","ConditionalVolume")
        if not adaptive:logit[:]=0.
        scale=x.std().clip(1.e-7)
        lib=self.lib[:,:67]
        training=(self.lib[:,67:]-lib.mean(1,keepdims=True))/lib.std(1,keepdims=True).clip(1.e-7)
        for _ in range(K):
            p=np.exp(logit-logit.max())
            p=.88*p/p.sum()+.12/len(p)
            den=w.diagonal(axis1=1,axis2=2).clip(1.e-24)
            score=(v*v).sum(2)/den
            if method in ("Volume","ConditionalVolume"):
                score=np.log(den)
            if method=="Spectral":
                # Align with the leading unresolved directions, retaining
                # some coverage of the remaining output components.
                weighted=np.einsum("qrd,qdc,qrc->qr",v,u,v,optimize=True)
                score=.3*score+.7*weighted/(den*np.trace(u,axis1=1,axis2=2)[:,None].clip(1.e-18))
            gain=p@score
            gain[seen]=-np.inf
            if allowed[seen].sum()>=cap:gain[allowed]=-np.inf
            j=int(np.argmax(gain))
            assert np.isfinite(gain[j])
            value=read(j)
            seen.append(j)
            a=w[:,:,j]/np.sqrt(den[:,j,None])
            b=v[:,j,:]/np.sqrt(den[:,j,None])
            u-=b[:,:,None]*b[:,None,:]
            v-=a[:,:,None]*b[:,None,:]
            w-=a[:,:,None]*a[:,None,:]
            if adaptive and method!="Prior":
                # A heavy-tailed predictive update. No feedback from
                # unrevealed values, interior labels or gradients.
                obs=(value-x.mean())/scale
                logit-=.55*np.log1p(((training[:,j]-obs)/.8)**2)
        return seen


def test():
    gen=np.random.default_rng(4187317)
    z={k:gen.normal(size=(n,189))for k,n in zip("abc",(67,16,288))}
    for noise in LEVELS:
        u,v,w=compile_maps(z,noise)
        r=[]
        for i in (2,87,21,54,0,16,78,234):
            den=np.sqrt(w[i,i])
            a=w[:,i]/den
            b=v[i]/den
            u-=np.outer(b,b)
            v-=np.outer(a,b)
            w-=np.outer(a,a)
            r.append(i)
            explicit=residual(z,r,noise)/residual(z,[],noise)[0]
            np.testing.assert_allclose(explicit**2,[np.trace(u),np.linalg.eigvalsh(u)[-1]],
                                       rtol=1.e-10,atol=1.e-13)
    return True
