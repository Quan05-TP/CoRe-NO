"""A finite family of exact advection solutions with identifiable and invisible perturbations.

These are mechanism checks only. They never supply measurements or labels to
the main experiment. The enumerated optimum knows this restricted prior.
"""
from pathlib import Path
import itertools,sys,io,zipfile
import numpy as np
from reach53.aperture import NAMES,N,CORE,design
from reach53 import archive as ar
from .registry import table

VELOCITIES=tuple(v for v in itertools.product(range(-10,11),repeat=2)if v!=(0,0))
GAPS=(14,4)
LEVEL=512.
PROBE="identity65a"


def center(v):return v-v.mean(-1,keepdims=True)


def norm(v):return np.linalg.norm(v,axis=-1)/4.


def enumerate_cases(g):
    layout=design(g)
    velocity=np.repeat(np.asarray(VELOCITIES),len(CORE),0)
    c=np.tile(np.array(CORE),(len(VELOCITIES),1))
    # Exact compact smooth bump support radius < 1/2. A point at an
    # integer coordinate receives 1 iff its position is the moving center.
    loc=layout[None,:,:,:2]-layout[None,:,:,2:]*velocity[:,None,None]
    signal=(loc==c[:,None,None]).all(-1)
    pilot=signal[:,0,:27].any(-1)
    assert np.all(signal[:,:,:27]==signal[:,:1,:27])
    idx=~pilot
    v=velocity[idx]
    p=c[idx]
    q=loc[idx]
    b=signal[idx]
    # Each case below represents two equally likely signs sharing (v,p).
    # A known background plane tags v without contributing spatial contrast.
    background=(q[...,0]+23*q[...,1])/LEVEL
    visible=b.any(2)
    z=np.asarray(CORE)[None]
    now=(p[:,None]==z).all(-1)
    last=(p[:,None]-v[:,None]==z).all(-1)
    increment=now.astype(float)-last.astype(float)
    y=center(increment)
    size=norm(y)
    assert (size>0.).all() and not b[:,:,:27].any()
    # Validate observability by inversion of the pilot only.
    code=-(background[:,0,18]-background[:,0,9])*LEVEL
    dx=((code+11)%23)-11
    recovered=np.stack([dx,(code-dx)/23],1)
    assert np.array_equal(recovered,v)
    return layout,v,p,background,b,visible,y,size


def solve(g):
    layout,v,p,h,b,visible,y,size=enumerate_cases(g)
    marker=np.column_stack((v,p))
    assert len(np.unique(marker,axis=0))==len(marker)
    # The optimum is verified by decoding actual measurements, using only
    # public designs and values. Neither c nor the sign reaches the decoder.
    for sign in (-1.,1.):
        readings=h+sign*b
        for a in range(N):
            est,known=decode(layout[a],readings[:,a])
            assert np.array_equal(known,visible[:,a])
            assert np.allclose(norm(est-sign*y),size*(~visible[:,a]),rtol=0,atol=1.e-14)
    rank=np.unique(v,axis=0,return_inverse=True)[1].reshape(-1)
    n=rank.max()+1
    losses=size[:,None]*(~visible)
    totals=np.stack([np.bincount(rank,weights=r,minlength=n)for r in losses.T],1)
    # Resolve the common square-root scale before deterministic ties.
    chosen=np.round(totals,12).argmin(1)[rank]
    freq=np.bincount(chosen,minlength=N)/len(chosen)
    sum_y=size.sum()
    fixed=losses.sum(0)/sum_y
    actual=losses[np.arange(len(v)),chosen].sum()/sum_y
    prior=freq@fixed
    clairvoyant=losses.min(1).sum()/sum_y
    assert clairvoyant<=actual+1.e-12 and actual<=fixed.min()+1.e-12
    assert fixed.min()<=prior+1.e-12 and prior<=1.+1.e-12
    assert visible.any() and (~visible.any(1)).any()
    out=dict(gap=g,velocities=n,all_pairs=len(VELOCITIES)*len(CORE),pairs=len(p),
           pilot_visible=len(VELOCITIES)*len(CORE)-len(p),no_separating_action=int((~visible.any(1)).sum()),
           only_one=int((visible.sum(1)==1).sum()),at_least_one=int(visible.any(1).sum()),
           flat=1.,fixed_min=float(fixed.min()),best_fixed=NAMES[fixed.argmin()],uniform=float(fixed.mean()),
           matched=float(prior),optimal=float(actual),hindsight=float(clairvoyant),
           gain_vs_fixed=100*(1-actual/fixed.min()),gain_vs_matched=100*(1-actual/prior),
           **{"risk_"+k:float(fixed[i])for i,k in enumerate(NAMES)},
           **{"freq_"+k:float(freq[i])for i,k in enumerate(NAMES)})
    info=[]
    for j in range(n):
        mask=rank==j
        x0,x1=v[mask][0]
        f=totals[j]/size[mask].sum()
        info.append(dict(gap=g,dx=int(x0),dy=int(x1),pairs=int(mask.sum()),
           any=int(visible[mask].any(1).sum()),mass=float(size[mask].sum()),
           optimal=NAMES[chosen[mask][0]],**dict(zip(NAMES,f))))
    return out,info


def decode(address,packet):
    assert packet.shape[1]==75
    code=-(packet[:,18]-packet[:,9])*LEVEL
    dx=((code+11)%23)-11
    velocity=np.stack((dx,(code-dx)/23),1)
    q=address[None,:,:2]-address[None,:,2:]*velocity[:,None]
    residual=packet-(q[...,0]+23*q[...,1])/LEVEL
    ids=np.arange(len(packet))
    ix=abs(residual).argmax(1)
    amplitude=residual[ids,ix]
    c=q[ids,ix]
    def evaluate(centers):
        return (centers[:,None]==np.asarray(CORE)[None]).all(-1).astype(float)
    pred=center(evaluate(c)-evaluate(c-velocity))*amplitude[:,None]
    return pred,abs(amplitude)>0.


def export(home):
    base=home/PROBE
    rows=[]
    cases=[]
    for g in GAPS:
        q,r=solve(g)
        rows.append(q)
        cases.extend(r)
        print(g,*[q[k]for k in ("pairs","no_separating_action","only_one","best_fixed","fixed_min",
                         "optimal","matched","hindsight","gain_vs_fixed","gain_vs_matched")],flush=True)
    stamps={}
    for name,r in (("ceiling.csv",rows),("velocity.csv",cases)):
        table(base/name,r)
        stamps[name]=ar.stamp(base/name)
    ar.put(base/"manifest.json",dict(sha256=stamps))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for name in sorted((*stamps,"manifest.json")):
            z.writestr(zipfile.ZipInfo(name),(base/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    sha=ar.sha(buf.getvalue())
    ar.write(home/("limits65_"+sha[:12]+".zip"),buf.getvalue())
    print("archive",sha,len(buf.getvalue()),flush=True)


if __name__=="__main__":export(Path(sys.argv[1]))
