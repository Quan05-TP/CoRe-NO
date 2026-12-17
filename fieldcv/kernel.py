"""Support-only prediction. Inputs are externally observed functions and query positions."""
import numpy as np
from scipy.spatial.distance import cdist


def features(d, sites):
    x = np.asarray(d['x'], dtype=np.float64)
    w = d['xm'][...,None].astype(float)
    x = np.where(w>0,x,0.)
    n = w.sum(1)
    mu = (x*w).sum(1)/n
    v = (x-mu[:,None])*w
    moment = np.hstack((mu,np.sqrt((v*v).sum(1)/n)))
    # First mixed moments and low-frequency test functions of the boundary.
    xy = x[:,:,:2]
    trig = np.concatenate([fn(k*np.pi*xy) for k in (1,2,4) for fn in (np.sin,np.cos)],2)
    cross = ((v.transpose(0,2,1) @ trig)/n[...,None]).reshape(len(x),-1)
    if sites and d['sy'].shape[1]:
        stride = d['sy'].shape[1]//sites
        if stride*sites!=d['sy'].shape[1] or not stride:
            raise ValueError('invalid sensor budget')
        panel = d['sy'][:,::stride].astype(float).reshape(len(x),-1)
        moment = np.hstack((moment,panel))
    return moment, cross


def standardized(a,b):
    center = a.mean(0)
    scale = a.std(0)
    keep = scale > 1.e-5*(1+abs(center))
    def project(x):
        return ((x[:,keep]-center[keep])/scale[keep]).clip(-5,5)
    return project(a),project(b)


def grams(s,z):
    m = max(1,s.shape[1])
    return s@s.T/m, z@s.T/m


def bank(a,b,legacy=False):
    """Grams for both contestants. Neither sees a validation field."""
    s,q = standardized(a[0],b[0])
    g,h = grams(s,q)
    if legacy:
        return [('lin',g,h,.01),('quad',g+.25*g*g,h+.25*h*h,.01)]
    u,v = standardized(a[1],b[1])
    gs,hs = grams(u,v)
    result = []
    for name,G,H in [('mean',g,h),('shape',.5*(g+gs),.5*(h+hs))]:
        for lam in (1.e-5,.01,.5):
            result.append((name+'-lin'+str(lam),G,H,lam))
            result.append((name+'-quad'+str(lam),G+.25*G**2,H+.25*H**2,lam))
        result.append((name+'-cube',(1+G/3)**3,(1+H/3)**3,1.e-5))
    for name,x,y in [('mean',s,q),('shape',np.hstack((s,u)),np.hstack((q,v)))]:
        d = max(1,x.shape[1])
        D = cdist(x,x,'sqeuclidean')/d
        E = cdist(y,x,'sqeuclidean')/d
        for decay in (.1,1.):
            result.append((name+'-rbf'+str(decay),np.exp(-decay*D),np.exp(-decay*E),.01))
    return result


def system(G,H,lam):
    # Unpenalized intercept. Fixed-design PRESS removes each reference response
    # from its own prediction. The reference inputs are known by design.
    n = len(G)
    c = np.eye(n)-1./n
    inverse = np.linalg.solve(c@G@c+lam*np.eye(n),c)
    smoother = 1./n + c@G@inverse
    pred = 1./n + (H-G.mean(0))@inverse
    np.fill_diagonal(smoother,0.)
    den = smoother.sum(1,keepdims=True)
    if np.min(den)<1.e-12:
        raise FloatingPointError('singular PRESS')
    return smoother/den, pred+(1.-pred.sum(1,keepdims=True))/n


def transport(s,q,y,bandwidth):
    """Interpolate each support field. Return query x reference x location x channel."""
    count,length = q.shape[:2]
    ref=s['q']
    # Repeated layouts make the pairwise operation a single matrix product.
    flat=q.reshape(-1,2)
    if np.array_equal(ref,np.broadcast_to(ref[:1],ref.shape)) and np.all(s['w']>0) and np.all(s['w']==s['w'][:1]):
        dist=cdist(flat,ref[0],'sqeuclidean')
        exact=dist<1.e-12
        if np.all(exact.sum(1)==1):
            out=y[:,exact.argmax(1)]
        else:
            A=spatial(dist,s['w'][0],bandwidth)
            out=(A@y)
        return out.reshape(len(ref),count,length,-1).transpose(1,0,2,3)
    out=np.empty((count,len(ref),length,y.shape[2]))
    for i in range(len(ref)):
        D=cdist(flat,ref[i],'sqeuclidean')
        out[:,i]=(spatial(D,s['w'][i],bandwidth)@y[i]).reshape(count,length,-1)
    return out


def spatial(D,w,bw):
    exact=(D<1.e-12)&(w>0)
    logit=-D/(2*bw*bw)
    logit[:,w==0]=-np.inf
    A=np.exp(logit-logit.max(1,keepdims=True))*w
    idx=exact.any(1)
    A[idx]=exact[idx]
    return A/A.sum(1,keepdims=True)


def decisions(err,style):
    """err is candidate x held-out reference x point x channel, spatially weighted."""
    m,n,p,c=err.shape
    risk=(err**2).sum(2).mean(1)
    if style=='global':
        return np.broadcast_to(np.eye(m)[risk.mean(1).argmin()][:,None],(m,c)).copy()
    if style=='channel':
        return np.eye(m)[risk.argmin(0)].T
    if style!='contrast':
        raise ValueError(style)
    # One correction direction per channel, estimated in reference space.
    # Keep a shared full-field winner as the intercept. Every candidate can
    # be shrunk all the way to zero according to its measured residual angle.
    start=risk.mean(1).argmin()
    residual=-err[start]
    delta=err-err[start]
    dot=(residual[None]*delta).sum(2)
    power=(delta**2).sum(2)
    # Cross-fit the scalar on all other object losses to penalize unstable gains.
    minus=lambda z:z.sum(1,keepdims=True)-z
    loo=np.clip(minus(dot)/np.maximum(minus(power),1.e-24),0.,1.)
    gain=2*loo*dot-loo**2*power
    score=gain.mean(1)-gain.std(1)/np.sqrt(n)
    choice=score.argmax(0)
    amount=np.clip(dot.sum(1)/np.maximum(power.sum(1),1.e-24),0.,1.)
    mix=np.zeros_like(risk)
    mix[choice,np.arange(c)]=amount[choice,np.arange(c)]
    mix[start]+=1.-mix.sum(0)
    return mix


def predict(s,z,style,sites=0,bandwidth=.12):
    if 'y' in z:raise ValueError('query labels forbidden')
    y=s['y'].astype(float)
    mu=y[s['w']>0].mean(0)
    sd=np.maximum(y[s['w']>0].std(0),1.e-7)
    y=(y-mu)/sd
    legacy=style=='legacy'
    items=bank(features(s,sites),features(z,sites),legacy)
    lo,pr=map(np.stack,zip(*(system(g,h,l) for _,g,h,l in items)))
    if legacy:
        phi=np.concatenate((np.ones_like(s['q'][...,:1]),s['q']-.5),-1)
        sig=(phi.transpose(0,2,1)@(y*s['w'][...,None])).reshape(len(y),-1)
        best=(((lo@sig)-sig)**2).sum((1,2)).argmin()
        mix=np.broadcast_to(np.eye(len(items))[best,:,None],(len(items),y.shape[2]))
    else:
        aligned=transport(s,s['q'],y,bandwidth)
        oof=(lo.transpose(1,0,2)@aligned.reshape(len(y),len(y),-1)).transpose(1,0,2)
        err=(oof.reshape(len(items),*y.shape)-y)*np.sqrt(s['w'][None,...,None])
        mix=decisions(err,style)
    coef=np.einsum('ksb,kc->sbc',pr,mix)
    pred=[]
    for i in range(0,len(z['q']),64):
        a=transport(s,z['q'][i:i+64],y,bandwidth)
        pred.append(np.einsum('nbpc,nbc->npc',a,coef[i:i+64]))
    return np.concatenate(pred)*sd+mu, dict(models=len(items),chosen={
        item[0]:w.tolist() for item,w in zip(items,mix) if w.max()>1.e-10})
