"""Conditional response refit with shared physical candidates and bounded updates."""
from time import perf_counter
import numpy as np
from scipy.spatial.distance import cdist
from .conditional import anchor_modes, mixture, inputs


def boundary_lift(d,q):
    """Candidate harmonic field on a square with declared mixed trace tokens.

    Raw columns are [x,y,alpha,beta,g,...] in this geometry. beta is the
    coefficient of the outward derivative. No hidden source values enter.
    The collocation operator is a prior only and may be ignored by the fit.
    """
    u=np.linspace(.02,.98,14)
    centers=np.vstack([np.column_stack((u,np.full_like(u,a)))[:,::step]
                       for step in (1,-1) for a in (-.075,1.075)])
    result=[]
    for i,t in enumerate(d['x']):
        b=t[d['xm'][i]].astype(float)
        p=b[:,:2]
        if not (len(b)>=100 and (np.minimum(p,1-p).min(1)<1.e-5).all()
                and (np.ptp(p,axis=0)>.99).all()
                and np.all((b[:,3]==0)|(b[:,3]==1)) and not b[:,5:].any()):
            return None
        normal=np.where(p<1.e-5,-1.,np.where(p>1.-1.e-5,1.,0.))
        r=p[:,None]-centers
        sq=(r*r).sum(2)
        phi=-.5*np.log(sq)
        deriv=-.5*(r*normal[:,None]).sum(2)/sq
        g=np.column_stack((b[:,2],b[:,2,None]*phi+b[:,3,None]*deriv))
        G=g.T@g
        G.flat[::len(G)+1]+=.00001*len(p)
        coef=np.linalg.solve(G,g.T@b[:,4])
        result.append(coef[0]-.5*np.log(cdist(q[i],centers,'sqeuclidean').clip(1.e-10))@coef[1:])
    return np.stack(result)[...,None]


def aligned_calibration(s,z,sites):
    # Flag layouts in which other objects may share calibration positions.
    valid=s['w']>0
    return valid.all() and len(np.unique(s['q'],axis=0))==2


def augmented_bank(s,z,sites):
    st,A,B,dx=inputs(s,z,sites)
    lift=boundary_lift(s,st['q']) if st['truth'].shape[-1]==1 else None
    if lift is not None:
        query=boundary_lift(z,z['q'])
        if query is None:raise ValueError('mixed trace geometry changed')
        A=np.concatenate((A,((lift-st['mu'])/st['sd'])[None]))
        B=np.concatenate((B,((query-st['mu'])/st['sd'])[None]))
    return st,A,B,dx


def conditioned(st,fit,raw,query,ay):
    fields=dict(anchor_modes(st,fit,raw,query,ay))
    # Whitened innovations can be enormous when reference residuals nearly
    # vanish in one component. Saturate each input before cross-channel
    # propagation. Clipping only the output fails to protect other channels.
    base=fields['none']
    std=np.sqrt(np.mean(fit**2,axis=(0,1))).clip(.02)
    delta=(ay-st['mu'])/st['sd']-raw[:,-1:]
    capped=2.5*std*np.tanh(delta/(2.5*std))
    safe=(raw[:,-1:]+capped)*st['sd']+st['mu']
    limited=dict(anchor_modes(st,fit,raw,query,safe))
    # Retain the diagonal stationary component of any clipped innovation.
    # When only one point is available in each support object a spatial
    # correlation length cannot be estimated. Use a common offset instead.
    direct=fields['offset'] if fit.shape[1]==1 else fields['stationary']
    low=limited['offset'] if fit.shape[1]==1 else limited['stationary']
    fields['bounded']=direct+limited['hybrid']-low
    fields['calibrated']=direct
    return fields


def evaluate(s,z,sites,anchored=False):
    if 'y' in z:raise ValueError('target field supplied')
    t0=perf_counter()
    z=z.copy()
    if anchored:
        aq,ay=z.pop('aq'),z.pop('ay')
        if aq.shape[1]!=1:raise ValueError('one anchor required')
        z['q']=np.concatenate((z['q'],aq),1)
        z['w']=np.concatenate((z['w'],np.ones((len(aq),1))),1)
    st,A,B,dx=augmented_bank(s,z,sites)
    shared=perf_counter()-t0
    for mode in (('kernel','response') if anchored else ('kernel','contrast','response')):
        start=perf_counter()
        raw,fit,_=mixture(A,B,st,dx,mode)
        fields=conditioned(st,fit,raw,z['q'],ay) if anchored else {'':raw}
        dt=perf_counter()-start
        for name,pred in fields.items():
            arm=mode+'_'+name if name else mode
            yield arm,pred*st['sd']+st['mu'],dict(seconds=shared+dt,common=shared,
                  steps=320,atoms=len(A),shared_positions=bool(aligned_calibration(s,z,sites)),
                  layout_aligned=bool(st['aligned']))
