"""Development of a response with a short sampling interval.

Use co-temporal sources only. Test spatial scale, time derivatives and
their interactions against true integration at shorter steps. No trajectory
used in H25/H26 evaluation is touched. Normalization and estimation
are shared by both observation geometries.
"""
import numpy as np
from . import retrospective as R
I=R.I
F0="83f09cb22057ed877daac907cc1406840a422e9906c30917da80381d3e6432af"
F1="6bac3e733f50813939b84880c20cfd8e36ccb03fb6c4d8d39cc325525e403b47"


def indices(mode):
    sites=I.sites()[I.arrays()[mode]]
    position={tuple(k):i for i,k in enumerate(sites)}
    current=[(x,y) for x,y,t in sites if not t]
    earlier=sorted(set(-sites[:,2]))
    common=[(x,y)for x,y in current if (x,y,-earlier[2]) in position]
    reg,all_,target=[],[],[]
    for flip in range(4):
        def obs(points,times):
            return [[position[19-x if flip&1 else x,19-y if flip&2 else y,t]
                           for x,y in points] for t in times]
        reg.append(obs(common,[-k for k in earlier[:4]]))
        all_.append(obs(current,[0,-1]))
        z=np.arange(40).reshape(4,10)
        target.append(z[::-1 if flip&1 else 1,::-1 if flip&2 else 1].ravel())
    return np.array(reg),np.array(all_),np.array(target),earlier[2:4]


def norm(q):
    return np.sqrt(np.mean(q*q,axis=-1,keepdims=True))


def features(x,mode):
    reg,a,inv,(lag,h)=indices(mode)
    r=x[:,a].astype(float)
    p,b=r[:,:,0],r[:,:,1]
    rate=p-b
    level=(p+b)*.5-.5
    y=x[:,reg].astype(float)
    slope=y[:,:,0]-y[:,:,1]
    d=(y[:,:,1]-y[:,:,2])/(lag-1)
    e=(y[:,:,2]-y[:,:,3])/(h-lag)
    acc=(slope-d)/lag
    curve=acc-(d-e)/(h-1)
    amp=norm(rate)
    u=norm(level-level.mean(-1,keepdims=True))+.003
    def std(z):
        return z/norm(z).clip(1.e-10)
    # Each component is homogeneous of degree one in the measured rate.
    f=np.array([1.,1.,-1.,-1.])[None,:,None]
    flat=(level/u)*f
    rate0=std(rate)*f
    acc0=std(acc)*f
    template=flat.reshape(len(x),4,2,-1)
    low=template.mean(-1)
    # Local differences across each densely sampled face, if present.
    z=(reg[:,0] if lag==2 else a[:,0])
    edge=x[:,z].astype(float)
    spatial=(edge-edge.mean(-1,keepdims=True))*f
    k=8 if lag==2 else 4
    group=spatial.reshape(len(x),4,-1,k)
    grad=group-group.mean(-1,keepdims=True)
    details=std(grad.reshape(len(x),4,-1))
    return dict(r=rate0,z=flat,a=acc0,j=std(curve)*f,b=low,g=details,
                c=std(level)*f,k=std(slope+acc)*f),amp,inv


def transform(y,inv):
    return y[:,inv]*np.array([1.,1.,-1.,-1.])[None,:,None]


def sample(mode,study,clock,history):
    assert R.H.checksum(study)==F0
    with np.load(study,allow_pickle=False)as z:
        train=z["study_plume_"+mode].reshape(-1,235)
        test=z["design_plume_"+mode].reshape(-1,235)
    with np.load(clock,allow_pickle=False)as z:
        rows=z["rows"]
        assert I.tag(rows)==F1
    x,y=R.onetime(history)
    sl=R.SLICES["OldDedalus"]
    split=dict(design=(test[:,:75],test[:,75:]),archive=(x[sl,R.H.MODES.index(mode)],y[sl]))
    for j,a in enumerate(rows):
        split["clock"+str(j)]=(a[:,I.arrays()[mode]],a[:,-160:])
    return (train[:,:75],train[:,75:]),split


def make(feat,layout,rank=0):
    z=np.concatenate([feat[k] for k in layout],2)
    if rank<0:
        # Spatially varying input-output differential. Fit every component
        # or the ten slow DCT modes in sensor ordering as a separable map.
        a,b=(feat[k] for k in layout[:2])
        if rank in (-2,-4):
            n=a.shape[-1]
            u=np.cos((np.arange(n)[:,None]+.5)*np.arange(10)[None,:]*np.pi/n)
            u=u/np.linalg.norm(u,axis=0)
            a,b=a@u,b@u
        if rank in (-3,-4):
            a,b=np.tanh(a),np.tanh(b)
        h=(a[:,:,:,None]*b[:,:,None,:]).reshape(*z.shape[:2],-1)
        return np.concatenate((z,h),-1)
    if not rank:
        return z
    # Deterministic random interactions of the signed local profile,
    # its motion, and the across-face response. Includes linear terms.
    r=np.random.default_rng(63287247+rank)
    w=r.normal(size=(z.shape[-1],rank*2))/np.sqrt(z.shape[-1])
    a,b=np.split(z@w,2,axis=-1)
    h=np.tanh(a)*np.tanh(b)
    return np.concatenate((z,h*2.5),-1)


def risk(p,t):
    a=norm(p-t).mean()/norm(t).mean()
    b=(p*t).sum()/(p*p).sum().clip(1.e-21)
    cos=(p*t).mean()/np.sqrt((p*p).mean()*(t*t).mean()).clip(1.e-21)
    return 100.*(1.-a),cos,b


def test(mode,study,clock,history,plans,span=1024):
    (x,y),groups=sample(mode,study,clock,history)
    # Build in blocks so higher-order maps do not multiply working memory.
    full=list(plans)
    for layout,rank in full:
        stat=0.
        for lo in range(0,len(x),span):
            sl=slice(lo,lo+span)
            feat,amp,idx=features(x[sl],mode)
            x0=make(feat,layout,rank)
            width=x0.shape[-1]
            y0=transform(y[sl,40:80],idx)
            a=np.concatenate((x0*amp,y0),-1).reshape(-1,width+40)
            stat+=a.T@a
        for ridge in (.03,.32):
            reg=stat[:width,:width]
            lam=ridge*reg.trace()/width
            w=np.linalg.solve(reg+lam*np.eye(width),stat[:width,width:])
            report={}
            deep=I.CORE%40
            for tag,(v,t)in groups.items():
                feat,amp,idx=features(v,mode)
                z=(make(feat,layout,rank)*amp)@w
                q=np.take_along_axis(z,idx[None],2)*np.array([1.,1.,-1.,-1.])[None,:,None]
                p=q.mean(1)[:,deep]
                report[tag]=[risk(c*p,t[:,I.CORE])for c in (.25,.55,1.)]
                report[tag].append(risk(p,t[:,40+deep]))
            yield dict(mode=mode,features=layout,rank=rank,ridge=ridge,test=report)
