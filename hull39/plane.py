"""Three independent continuations sharing a fixed pilot.

All fields at all sensor times are produced by forward simulation.
The synthetic design is a diagnostic of one finite library, not a
trial on observations of an unknown system.
"""
from pathlib import Path
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from . import design as D,action
from aperture32.data import GRID,FIXED,START

ANGLE=np.arange(3)*(2.*np.pi/3.)
PHASES=np.stack([np.cos(ANGLE),np.sin(ANGLE)],1)


def modes(family,radius,period=1.,heading=.0,viscosity=.035,speed=1.16):
    from resolve31 import twins
    k=twins.modes(radius)
    spectral=(k*k).sum(1)
    envelope=(1.+spectral/.21)**(-.64)
    def evaluate(points):
        phase=points[:,:2]@k.T
        t=period*points[:,2:]
        if family=="sound":
            lag=t*(speed*np.sqrt(spectral))
            f=np.concatenate([phase+lag,phase-lag],1)
            b=np.exp(1j*f)*np.tile(envelope,2)/np.sqrt(2.)
        elif family=="transport":
            c,s=np.cos(heading),np.sin(heading)
            drift=k@(np.array([[c,-s],[s,c]])@np.array([.37,-.64]))
            b=np.exp(1j*(phase-t*drift)-viscosity*spectral*(t+4.*period))*envelope
        else:raise KeyError(family)
        return np.c_[b.real,b.imag]/np.linalg.norm(envelope)
    h=evaluate(GRID)
    r=twins.output_grid()
    b=evaluate(r+[0.,0.,1.])-evaluate(r)
    if heading==0. and viscosity==.035 and speed==1.16:
        ref=twins.design(family,radius,period)
        np.testing.assert_allclose(h[FIXED],ref[0],atol=1.e-13,rtol=1.e-13)
        np.testing.assert_allclose(b,ref[1],atol=1.e-13,rtol=1.e-13)
    return h,b


def plane(h,b,ids,offset=0):
    # Choose two principal modes in the target block that were invisible
    # at the selected measurements. This is a diagnostic using the true
    # forward law. Normalize response, not latent energy, within a plane.
    _,s,v=np.linalg.svd(h[ids],full_matrices=True)
    n=int((s>s[0]*1.e-11).sum())
    ker=v[n:].T
    u,t,w=np.linalg.svd(b@ker,full_matrices=False)
    if len(t)<offset+2 or t[offset+1]<1.e-10:raise ValueError('no second direction')
    plane=ker@w[offset:offset+2].T
    assert abs(h[ids]@plane).max()<1.e-9
    scale=t[offset:offset+2]
    coeff=PHASES@(plane*(scale.min()/scale)).T
    x=coeff@h.T
    y=coeff@b.T
    np.testing.assert_allclose(y@y.T,scale.min()**2*(PHASES@PHASES.T),atol=1.e-12)
    return x,y,scale.min()


def triple(h,b,ids,offset=0,rate=.1,absolute=None):
    x,y,s=plane(h,b,ids,offset)
    # Unit coefficient radius. Tolerance is in common physical units
    # when absolute is supplied. Otherwise fractions of hidden RMS.
    r=rate*s/4. if absolute is None else absolute
    assert r>0.
    return D.Case(x,y,r)


def study(folders):
    from resolve31 import sensor_pairs as S
    grid,base=S.measurements()
    assert np.array_equal(grid,GRID) and np.array_equal(base,FIXED)
    original=[]
    names=[]
    for key in ("sound","transport"):
        for radius in (5,7):
            for period in (.5,1.,1.5):
                h,b=modes(key,radius,period)
                for d in (0,2):
                    original.append(triple(h,b,FIXED,d,.1))
                    names.append((key,radius,period,d))
    measures=[]
    continuum=[]
    for j in range(4):
        with np.load(folders/"challenge"/f"sensitivity{j}.npz")as f:
            for view in range(2):
                h,b=f["x"][view],f["y"][view]
                continuum.append((h,b,float(f["scale"])))
                for d in (0,2):
                    c=triple(h,b,FIXED,d,.1)
                    original.append(c)
                    names.append(("tangent"+"HV"[view],j,.5,d))
    assert len(original)==40
    for name,c in zip(names,original):
        single=D.verify([c],FIXED,.1)
        assert len(single[1])==1 and len(single[1][0].indices)==3
        # Every pair admits at least 1 - sqrt(.75) fractional RMS gain.
        for i in range(3):assert abs(action.relative(np.delete(c.y,i,axis=0)).lo-.25)<2.e-8
        assert D.verify([c],np.arange(333),.1)[0]>.1
        measures.append(dict(family=name[0],index=name[1],period=name[2],mode=name[3],
            tolerance=c.err,peak=np.ptp(c.x,axis=0)[FIXED].max(),
            span=np.ptp(c.x,axis=0).max(),separators=len(single[1][0].separators)))
    return original,names,measures,continuum


def schedules(cases,level,retain=75,sites=None):
    # Give each additional reading unit cost. When retain=16 the
    # optimization can replace all other reports. When retain=75,
    # the final active count is larger than the original 75.
    extra=dict(sites=GRID[:,:2],limit=sites)if sites else {}
    ids,cuts,history=D.design(cases,level,required=FIXED[:retain],**extra)
    assert ids is not None
    novel=np.setdiff1d(ids,FIXED[:retain])
    print("design",level,retain,sites,len(ids),len(cuts),len(history),
          [len(x)for x in cuts][:6],"new",novel.tolist(),flush=True)
    assert D.verify(cases,ids,level)[0]>=level-2.e-9
    return ids,cuts,history


def save(dest,rows):
    with dest.open("w",newline="",encoding="utf8")as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader();w.writerows(rows)


def run(folders,destination):
    destination.mkdir(exist_ok=True)
    with threadpool_limits(1):
        original,names,measures,tangents=study(folders)
        save(destination/"alternatives.csv",measures)
        out=[]
        for level in (.1,.5):
            for retain in (75,16):
                ids,cuts,hist=schedules(original,level,retain)
                use=np.setdiff1d(ids,FIXED[:retain])
                if retain==16:
                    rest=np.setdiff1d(FIXED,ids)
                    ids=np.r_[ids,rest[:75-len(ids)]]
                    assert len(ids)==75 and set(START)<=set(ids)
                assert len(ids)==len(set(ids))
                assert D.verify(original,ids,level)[0]>=level-2.e-9
                for j,c in enumerate(original):
                    key,index,period,offset=names[j]
                    if key in ("sound","transport"):h,b=modes(key,index,period)
                    else:h,b,_=tangents[index*2+int(key.endswith("V"))]
                    g=np.linalg.svd(h[ids],compute_uv=False)
                    freedom=h.shape[1]-int(np.sum(g>g[0]*1.e-11))
                    again=None
                    if freedom>=offset+2:
                        again=triple(h,b,ids,offset,absolute=c.err)
                        assert D.verify([again],ids,level)[0]<1.e-8
                    # Magnitude matters. An invisible field may shrink,
                    # even if the relative certificate fails completely.
                    amp=lambda u:np.mean(u.y**2)**.5
                    out.append(dict(floor=level,retain=retain,cuts=len(cuts),rounds=len(hist),
                        budget=len(ids),sites=len(np.unique(GRID[ids,:2],axis=0)),
                        added=" ".join(map(str,use)),schedule=" ".join(map(str,ids)),
                        family=key,index=index,period=period,mode=offset,
                        guaranteed=D.verify([c],ids,level)[0],initial=amp(c),
                        null=freedom,remaining=amp(again)if again else "",
                        ratio=amp(again)/amp(c)if again else "",
                        peak=np.ptp(again.x[:,ids],axis=0).max()if again else ""))
        save(destination/"redesign.csv",out)
