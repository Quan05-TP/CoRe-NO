"""Falsifiable local geometry experiment using TRAINING archives only.

The observations in this experiment are constructed differential arrival
times, not new arrivals detected from an image or a waveform by a network.
"""
import math,sys,json,time
from pathlib import Path
from collections import defaultdict
import torch
import numpy as np
from effects import publish
from stage import sha
from contrast560 import column_space,Elimination,Envelope,check
from orbit550 import learn,describe
from probe520 import data
from project521 import expand

def geometry(home,task):
    angles=[]
    for k in range(4):
        slot=k+(0 if task=='sv'else 4)
        p=home/'phase'/f'phase{slot}.npz'
        with np.load(p,allow_pickle=False)as a:
            assert np.array_equal(a['columns'],np.arange(8*k,8*k+8))
            angles.append(a['theta'].astype(float))
    q=np.concatenate(angles)
    assert q.shape==(32,3)and np.isfinite(q).all()
    u=np.stack((np.cos(q[:,0]),np.sin(q[:,0])),1)
    r=q[:,2:3]/128.
    rate=q[:,1:2]/128.
    assert (r>0).all() and (rate>0).all()
    return u,rate,r

def derivative(geom,z):
    # phase.projection uses rate0*(sqrt(1+2*r0*u+r0^2*|z|^2)-1)/r0
    u,k,r=geom
    h=u+r*z
    return k*h/np.linalg.norm(h,axis=1,keepdims=True)

def arrival(geom,z):
    u,k,r=geom
    return (k/r)[:,0]*(np.linalg.norm(u+r*z,axis=1)-1.)

def pair(x):
    # A deterministic training-geometry probe. No use of a held-out image.
    i,j=np.unravel_index(np.argmax(x),x.shape)
    a,b=np.ogrid[:256,:256]
    mask=(a-i)**2+(b-j)**2>=45.**2
    g,h=np.unravel_index(np.argmax(np.where(mask,x,-1.)),x.shape)
    assert x[i,j]>0 and x[g,h]>0
    return np.array([[i,j],[g,h]],dtype=float)-127.5

def normalized(v):return v/np.linalg.norm(v)

def angle(x,y):
    # Use the residual singular value so exact intersections stay visible.
    a,b=column_space(x),column_space(y)
    if a.shape[1]>b.shape[1]:a,b=b,a
    return float(np.linalg.svd(a-b@(b.T@a),compute_uv=False)[-1])

def task_basis(home,task):
    z=data(home,task,'train')[:10500].contiguous()
    spaces,n=learn(z,expand(z))
    assert [(len(a),len(b))for a,b in spaces]==[(4,3),(6,6)]
    print('calibration',task,n,describe(spaces),flush=True)
    return [u.double().numpy().T.copy()for u,g in spaces]

def configurations(points,geom):
    a,b=[derivative(geom,z) for z in points]
    return [('one',a,1,np.eye(2)),
            ('rigid',np.vstack([a,b]),2,np.eye(2)),
            ('relative',np.block([[a,np.zeros_like(a)],[np.zeros_like(a),b]]),
             2,np.array([[-1.,0.,1.,0.],[0.,-1.,0.,1.]])/math.sqrt(2.))]

def assess(inp,c,eps,model):
    f=model.field(inp,c,eps)
    if f is None:return 'none',np.nan,np.nan,0
    center,rad,rows=f
    if center is None:return 'ambiguous',np.nan,np.nan,len(rows)
    return 'bounded',center,rad,len(rows)

def summarize(rows):
    out=[]
    for key,items in sorted(rows.items()):
        task,mode,truth,assumed=key
        a=np.asarray(items,float)
        assert a.shape[1]==8
        n=len(a)
        feasible=a[:,0]==1
        v=a[feasible]
        finite=lambda vals:float(np.mean(vals[np.isfinite(vals)]))if np.isfinite(vals).any()else ''
        out.append(dict(task=task,geometry=mode,truth=truth,model=assumed,n=n,
            finite=int(feasible.sum()),incompatible=int((a[:,0]==0).sum()),
            unbounded=int((a[:,0]==-1).sum()),inside=int(v[:,1].sum()),
            mean_radius=finite(v[:,2]),mean_error=finite(v[:,3]),mean_pooled_radius=finite(v[:,4]),
            pooled_also_bounded=int(np.isfinite(v[:,4]).sum()),
            smaller_than_pooled=int((v[:,2]+1.e-7<v[:,4]).sum()),
            unique=int((v[:,5]==1).sum()),mean_global_radius=finite(v[:,6]),
            mean_containing_span_sine=finite(v[:,7])))
    return out

def geometry_control(G,sub):
    q=column_space(G)
    rng=np.random.default_rng(15934)
    V=column_space(rng.normal(size=(32,sub.shape[1])))
    W=column_space(V-q@(q.T@V))
    assert W.shape==V.shape and angle(q,W)>.999
    other=np.column_stack((q[:,0],W[:,1:]))
    assert angle(q,other)<1.e-9
    x=Elimination(G,W)
    y=Elimination(G,other)
    assert x.cost(q[:,0]@G)<np.inf
    assert math.isinf(y.cost(q[:,0]@G))
    # One can choose an identifiable perpendicular contrast despite one
    # unobservable displacement direction.
    assert y.cost(q[:,1]@G)<np.inf

def run(home,task):
    assert task in ('sv','sm') and __debug__
    torch.set_num_threads(3)
    check()
    top=home/'parallax561'
    top.mkdir(exist_ok=True)
    B=task_basis(home,task)
    geom=geometry(home,task)
    U=column_space(np.column_stack(B))
    assert U.shape==(32,10)
    free=np.eye(32)
    center=derivative(geom,np.zeros(2))
    geometry_control(center,U)
    d=home/'cache'/task/'train'/'pressure.npy'
    assert sha(d)==json.loads(d.with_suffix('.json').read_bytes())['sha256']
    x=np.load(d,mmap_mode='r',allow_pickle=False)
    assert x.shape==(14000,256,256)
    rows=defaultdict(list)
    config=defaultdict(list)
    rng=np.random.default_rng(693111)
    eps=.15
    for j,img in enumerate(x[-128:]):
        z=pair(img)
        for u in z:
            dtest=np.column_stack([(arrival(geom,u+1.e-4*g)-arrival(geom,u-1.e-4*g))/2.e-4 for g in np.eye(2)])
            assert np.max(np.abs(dtest-derivative(geom,u)))<1e-6
        for mode,G,n,contrasts in configurations(z,geom):
            models={'union':Envelope(G,[np.tile(s,(n,1))for s in B]),
                    'pooled':Envelope(G,[np.tile(U,(n,1))]),
                    'free':Envelope(G,[np.tile(free,(n,1))])}
            for name,W in [('piece',B[0]),('smooth',B[1]),('pooled',U),('free',free)]:
                val=angle(G,np.tile(W,(n,1)))
                config[task,mode,name].append(val)
            # Same object perturbation, additive error and timing norm in
            # all cases. Ensure a mixed distortion can be in the pooled
            # space or outside it, independently of measurement error.
            vec=.25*normalized(rng.normal(size=G.shape[1]))
            noise=.85*eps*normalized(rng.normal(size=G.shape[0]))
            da,db=[normalized(s@rng.normal(size=s.shape[1]))for s in B]
            v=rng.normal(size=32)
            off=normalized(v-U@(U.T@v))
            mixed=normalized(da+db)
            samples={'piece':da,'smooth':db,'mix_inside':mixed,'mix_outside':normalized(mixed+.3*off)}
            for c in contrasts:
                # Under an unrestricted common field the rigid motion of
                # a single point is unbounded. Relative displacement may be
                # bounded if there are two geometrically distinct anchors.
                global_cost={a:m.worst(c)[0]for a,m in models.items()}
                assert np.isclose(global_cost['union'],global_cost['pooled'],rtol=1e-6)
                for label,v in samples.items():
                    y=G@vec+np.tile(4.*v,n)+noise
                    values={name:assess(y,c,eps,m) for name,m in models.items()}
                    for name,(status,vhat,r,k) in values.items():
                        expected=(name=='free' or label in ('piece','smooth')or
                                  (name=='pooled'and label=='mix_inside'))
                        if expected:assert status!='none',(mode,label,name)
                        inside=abs(c@vec-vhat)<=r+1.e-8
                        if expected and status=='bounded':assert inside
                        if status=='bounded':
                            assert r<=eps*global_cost[name]+1.e-7
                            if name=='union':
                                assert values['pooled'][0]=='bounded'
                                assert abs(values['pooled'][1]-vhat)+r<=values['pooled'][2]+1.e-7
                        s=1 if status=='bounded'else (0 if status=='none'else -1)
                        cost=eps*global_cost[name]
                        ref=values['pooled'][2]if values['pooled'][0]=='bounded'else np.nan
                        rows[task,mode,label,name].append((s,int(inside),r,abs(vhat-c@vec),
                           ref,k,cost,angle(G,np.tile(U if name!='free'else free,(n,1)))))
        if j%32==31:print('probed',task,j+1,flush=True)
    entries=summarize(rows)
    assert len(entries)==36
    pub=[]
    for (t,m,a),values in sorted(config.items()):
        pub.append(dict(task=t,geometry=m,model=a,n=len(values),
                    mean_sine=float(np.mean(values)),median_sine=float(np.median(values)),
                    low_sine=float(np.quantile(values,.05)),center_sine=angle(center,dict(piece=B[0],smooth=B[1],pooled=U,free=free)[a])))
    publish(top/(task+'_angles.csv'),pub)
    publish(top/(task+'_bounds.csv'),entries)
    print('complete geometry',task,len(entries),len(pub),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
