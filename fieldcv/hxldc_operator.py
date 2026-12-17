"""Driver-conditioned site values with symmetric spatial priors and block PRESS."""
import numpy as np
from .kernel import system
from .continuation import kriging, optimize, space_bank


def driver_fit(s,z,trace=False):
    """Predict each observed site from external features, excluding self in calibration."""
    n,l,c=s["y"].shape
    if not np.all(s["w"]>0) or not np.all(s["xm"]) or not np.all(z["xm"]):
        raise ValueError("expected compact complete reference sites and drivers")
    x = np.vstack([d["x"][:,:,2:].astype(float).mean(1) for d in (s,z)])
    if trace:
        last=np.vstack([d["x"][:,-1,2:].astype(float) for d in (s,z)])
        # Where a varying trace has a constant endpoint use the mean instead.
        x=np.where(last[:n].std(0)>1.e-5,last,x)
    sd=x[:n].std(0)
    x=((x-x[:n].mean(0))/sd.clip(1.e-6))[:,sd>1.e-5]
    # One shared family of input features, independent of task identity.
    x=np.column_stack((np.ones(len(x)),x/np.sqrt(max(1,x.shape[1]))))
    q,inv=np.unique(s["q"].reshape(-1,2),axis=0,return_inverse=True)
    inv=inv.reshape(n,l)
    val=[]
    for j in range(len(q)):
        rows,cols=np.nonzero(inv==j)
        if len(set(rows))!=len(rows) or len(rows)<4:
            raise ValueError("four distinct objects per site required")
        y=s["y"][rows,cols].astype(float)
        g=(x@x[rows].T)**2
        lo,pr=system(g[rows],g,.01)
        pr[rows]=lo
        mean=np.broadcast_to(y.mean(0),(len(x),c)).copy()
        mean[rows]=(y.sum(0)-y)/(len(rows)-1)
        val.append(np.stack([mean,pr@y]))
    return q,inv,np.stack(val,axis=2)


def charts(q,reflection=True):
    x=q.astype(float)
    d=np.minimum(x,1.-x)
    yield x
    yield np.column_stack([x,np.exp(-10*d)])
    yield np.column_stack([x,2*d])
    yield np.arcsin((2*x-1).clip(-1,1))/np.pi
    if not reflection:
        for j in (0,1):
            for scale in (.25,.6,2.5):
                a=x.copy()
                a[:,j]*=scale
                yield a
        return
    yield np.column_stack([d[:,0]*2,x[:,1],.18*x[:,0]])
    yield np.column_stack([d[:,1]*2,x[:,0],.18*x[:,1]])
    yield np.column_stack([2*d,.2*x])
    yield np.column_stack([2*np.sort(d,axis=1),.13*x])
    yield np.column_stack([3*d.min(1),np.linalg.norm(x-.5,axis=1),.08*x])
    yield np.column_stack([np.linalg.norm(x-.5,axis=1),.04*x])


def spatial(q,r,axis,block,reflection=True):
    """Kriging matrix per chart and kernel. Every fold omits all objects at held sites."""
    if block:
        # Partition the distinct coordinate values without splitting repeated levels.
        levels=np.unique(q[:,axis])
        groups=[np.flatnonzero(np.isin(q[:,axis],g)) for g in np.array_split(levels,3) if len(g)]
        if len(groups)<2:
            raise ValueError("insufficient levels")
    cal=[]; query=[]
    source=np.eye(len(q))
    for chart,points in zip(charts(q,reflection),charts(r,reflection)):
        for _,family,k,lam in space_bank()[:3]:
            spec=('raw',family,k,lam)
            A=kriging(chart,points,source,spec)[0]
            if block:
                B=np.empty((len(q),len(q)))
                for g in groups:
                    keep=np.ones(len(q),bool)
                    keep[g]=False
                    B[g]=kriging(chart[keep],chart[g],source[keep],spec)[0]
            else:
                B=kriging(chart,chart,source,spec,omit=True)[0]
            query.append(A)
            cal.append(B)
    return np.stack(cal),np.stack(query)




def wall_channels(s,r):
    """Exploratory unit disk prior from the training geometry, transferred only from support."""
    radius=np.linalg.norm(s["q"]-.5,axis=-1)
    observed=radius>=.498
    if radius.max()>.502 or not observed.any():
        return np.zeros((len(r),s['y'].shape[-1]),bool)
    zero=np.all(s['y'][observed]==0,axis=0)
    return (np.linalg.norm(r-.5,axis=1)>=.498)[:,None]&zero


def one_fit(s,z,axis,include_anchor=False,trace=False):
    if 'y' in z:
        raise ValueError("target leakage")
    n=len(s['q'])
    q,inv,v=driver_fit(s,z,trace)
    query=z['q']
    if include_anchor:
        query=np.concatenate([query,z['aq']],axis=1)
    r,out=np.unique(query.reshape(-1,2),axis=0,return_inverse=True)
    out=out.reshape(query.shape[:2])
    y=s["y"].astype(float)
    scale=y.std((0,1)).clip(1.e-7)
    wall=wall_channels(s,r)
    for reflection in (False,True):
        for block in (False,True):
            B,A=spatial(q,r,axis,block,reflection)
            train=np.einsum("frs,dnsc->dfnrc",B,v[:,:n],optimize=True)
            train=train[:,:,np.arange(n)[:,None],inv,:].reshape((-1,)+y.shape)
            coef=optimize((train/scale)[:,None],None,y/scale,s['w'],'stack',320)
            matrix=np.einsum('dfc,frs->drsc',coef.reshape(2,30,-1),A)
            field=np.einsum('drsc,dnsc->nrc',matrix,v[:,n:])
            name=('fold' if reflection else 'stretch')+('_block' if block else '_point')
            for correct in (False,True):
                pred=np.where(wall&correct,0.,field)[np.arange(len(out))[:,None],out]
                m=name+('_wall' if correct else '')
                if include_anchor:
                    delta=z['ay']-pred[:,-1:]
                    gap=np.linalg.norm(z['q']-z['aq'],axis=-1,keepdims=True)
                    base=pred[:,:-1]
                    yield m+'_none',base
                    for radius,label in [(.16,'short'),(.64,'long')]:
                        result=base+np.exp(-gap/radius)*delta
                        yield m+'_'+label,np.where(wall[out[:,:-1]]&correct,0.,result)
                else:
                    yield m,pred


def predict(s,z,axis,include_anchor=False):
    for trace in (False,True):
        for m,pred in one_fit(s,z,axis,include_anchor,trace):
            yield ('end_' if trace else '')+m,pred
