"""Census over signed step advection, independent of the H66 product data.

Use on a cluster CPU. The private cache contains generated data only. A final
reader sees only one unique packet at a time and never sees the atom index.
"""
from pathlib import Path
import sys
import numpy as np
from reach53.aperture import COMMON,N,NAMES,design
from reach53 import archive as ar
from .brackets66 import QUERY,R,VECTORS,positions
from .layer66 import occupancy

GAPS=(14,4)
FOLDER="front66a"
WIDTH=8.
SCORE=("upper","lower","variance","classification","ambiguous","path_only","response_only",
       "both","neither")
POLICY=("Optimal","Variance","Classify","Determine","Uniform","Matched")+NAMES


def census(g):
    plans=design(g)
    assert plans.shape==(6,75,3)
    assert np.array_equal(plans[:,:COMMON],np.broadcast_to(plans[0,:COMMON],(N,COMMON,3)))
    grid,links=np.unique(np.concatenate([plans.reshape(-1,3),QUERY]),axis=0,return_inverse=True)
    links=links.ravel()
    data=links[:-32].reshape(N,75)
    query=links[-32:]
    assert not set(data.ravel()).intersection(query)
    rows=[]
    for k,z in enumerate(positions(grid)):
        bounds=np.unique(np.r_[-WIDTH,z[(z>-WIDTH)&(z<WIDTH)],WIDTH])
        a,b=bounds[:-1],bounds[1:]
        t=(a+b)*.5
        assert np.all(a<t)and np.all(t<b)
        hi=z[None]>t[:,None]
        for sign in (-1,1):
            bits=hi if sign==1 else ~hi
            q=bits[:,query].astype("i1")
            y=q[:,16:]-q[:,:16]
            y=y-y.mean(1,keepdims=True)
            rows.append(dict(bits=bits,y=y,path=np.full(len(t),k),sign=np.full(len(t),sign),
                tau=t,w=(b-a)/(4.*WIDTH*R)))
    d={k:np.concatenate([r[k]for r in rows])for k in rows[0]}
    np.testing.assert_allclose(np.bincount(d["path"],d["w"]),1./R,rtol=1.e-13)
    assert np.max(abs(d["y"].mean(1)))==0. and np.min(d["w"])>0
    return d,data


def rms(z):
    return np.sqrt(np.mean(z*z,axis=-1))


def reduce_sum(group,x,k):
    if x.ndim==1:return np.bincount(group,x,minlength=k)
    return np.stack([np.bincount(group,t,minlength=k) for t in x.T],1)


def geometric(group,y,w):
    """Jointly solve all the conditional l2-median problems.

    Produce rigorous supporting-plane bounds in real arithmetic, with
    ordinary double precision error in the implementation. Snap very
    close iterates to the atom before computing a coincidence gradient.
    Minimize over a finite convex hull for the lower bound.
    """
    size=len(w)
    k=group.max()+1
    assert y.shape==(size,16)
    mass=reduce_sum(group,w,k)
    assert mass.min()>0.
    x=reduce_sum(group,w[:,None]*y,k)/mass[:,None]
    sq=reduce_sum(group,w*rms(y-x[group])**2,k)
    uid=np.unique(y,axis=0,return_inverse=True)[1].ravel()
    unique,first,inv=np.unique(group*(uid.max()+1)+uid,return_index=True,return_inverse=True)
    inv=inv.ravel()
    a=group[first]
    assert (np.diff(a)>=0).all()
    counts=np.bincount(a,minlength=k)
    yy=y[first]
    p=reduce_sum(inv,w,len(first))/mass[a]
    majority=np.flatnonzero(p>=.5)
    x[a[majority]]=yy[majority]
    upper=np.full(k,np.inf)
    lower=np.zeros(k)
    active=np.arange(k)
    for it in range(4001):
        start=np.r_[0,np.flatnonzero(np.diff(a))+1]
        assert np.array_equal(a[start],np.arange(len(active)))
        gap=x[active][a]-yy
        norm=np.linalg.norm(gap,axis=1)
        near=norm<1.e-11
        if near.any():
            x[active[a[near]]]=yy[near]
            gap=x[active][a]-yy
            norm=np.linalg.norm(gap,axis=1)
        masks=norm==0.
        discount=np.divide(p,norm,out=np.zeros_like(norm),where=~masks)
        raw=np.add.reduceat(gap*discount[:,None],start,axis=0)
        coincident=np.add.reduceat(p*masks,start)
        r=np.linalg.norm(raw,axis=1)
        factor=np.maximum(0.,1.-coincident/np.maximum(1.e-300,r))
        grad=raw*factor[:,None]
        value=np.add.reduceat(p*norm,start)/4.
        margin=np.maximum.reduceat(np.einsum("ij,ij->i",gap,grad[a]),start)/4.
        lower[active]=np.maximum(lower[active],value-margin)
        upper[active]=np.minimum(upper[active],value)
        if np.max(lower[active]-upper[active])>2.e-12:raise ArithmeticError("invalid bound")
        keep=(upper[active]-lower[active])>5.e-11
        if not keep.any():break
        den=np.add.reduceat(discount,start)
        x[active[keep]]-=grad[keep]/den[keep,None]
        active=active[keep]
        which=keep[a]
        a=(np.cumsum(keep)-1)[a[which]]
        yy=yy[which]
        p=p[which]
    assert np.isfinite(upper).all()
    return mass*upper,mass*np.minimum(upper,lower),sq,counts


def verify():
    y=np.eye(16)[[0,1,0,1,2,3,4,0,1,0]]
    a=np.repeat(np.arange(4),[2,3,2,3])
    w=np.array([.3,.7,1/3,1/3,1/3,.5,.5,.2,.4,.4])
    u,l,sq,n=geometric(a,y,w)
    ref=[.3*np.sqrt(2),np.sqrt(2/3),.5*np.sqrt(2),.4*np.sqrt(2)]
    np.testing.assert_allclose(u,np.array(ref)/4,atol=1.e-12)
    np.testing.assert_allclose(l,u,atol=1.e-12)
    assert n.tolist()==[2,3,2,2]
    np.testing.assert_allclose(sq,[.42/16,2./48,.5/16,.48/16])
    # Moving threshold moments by conditional CDFs. This calculation
    # never enumerates query atoms or groups them by joint rank.
    worst=0.
    for g in GAPS:
        for plan in design(g):
            z=positions(plan)
            q=positions(QUERY)
            tab=occupancy(plan)
            knots=np.sort(z[:,:COMMON],axis=1)
            target=np.zeros_like(tab[:,:,1])
            for i,(obs,core)in enumerate(zip(z,q)):
                k=np.sort(obs)
                a,b=k[:-1],k[1:]
                parent=np.searchsorted(knots[i],(a+b)/2)-1
                use=(parent>=0)&(parent<COMMON-1)
                a,b,parent=a[use],b[use],parent[use]
                cdf=np.clip((core[None]-a[:,None])/(b-a)[:,None],0.,1.)
                delta=cdf[:,16:]-cdf[:,:16]
                weight=(b-a)/np.diff(knots[i])[parent]
                np.add.at(target[i],parent,weight*delta.var(axis=1))
            worst=max(worst,float(np.max(np.abs(target-tab[:,:,1]))))
    assert worst<2.e-12
    return worst


def tokens(d,idx,known):
    codes=np.packbits(d["bits"][:,idx],axis=1)
    if known:codes=np.column_stack((codes,d["path"]))
    _,pos,group=np.unique(codes,axis=0,return_index=True,return_inverse=True)
    return pos,group.ravel()


def summarize(d,group,pilot):
    y,w,paths=d["y"],d["w"],d["path"]
    n=group.max()+1
    lower=np.full(n,len(w))
    np.minimum.at(lower,group,pilot)
    assert np.array_equal(lower[group],pilot)
    starts,inv=np.unique(group*R+paths,return_inverse=True)
    pmass=np.bincount(inv.ravel(),weights=w)
    counts=np.bincount(starts//R)
    best=np.zeros(n)
    np.maximum.at(best,starts//R,pmass)
    mass=np.bincount(group,w)
    u,l,s,ny=geometric(group,y,w)
    a=counts==1
    b=ny==1
    terms=np.column_stack((u,l,s,mass-best,mass*(~b),mass*(a&~b),mass*(b&~a),
                          mass*(a&b),mass*(~a&~b)))
    assert len(SCORE)==terms.shape[1]
    np.testing.assert_allclose(terms[:,5:].sum(1),mass,atol=1.e-14)
    return reduce_sum(lower,terms,pilot.max()+1)


def first_min(z):
    return np.argmax(z<=z.min(1,keepdims=True)+1.e-13,axis=1)


def policy(weights,metrics):
    """Return the expected optimal-reader loss after a given purchase rule."""
    return dict(zip(SCORE,np.einsum("pa,pad->d",weights,metrics).tolist()))


def summaries(g,d,idx,known):
    first,pilot=tokens(d,idx[0,:COMMON],known)
    mass=np.bincount(pilot,d["w"])
    truth=float(d["w"]@rms(d["y"]))
    base=summarize(d,pilot,pilot)
    metrics=[]
    cache=dict(initial=d["bits"][first][:,idx[0,:COMMON]],pilot=pilot,mass=mass)
    for j,block in enumerate(idx):
        unique,group=tokens(d,block,known)
        packet=d["bits"][unique][:,block]
        spec=summarize(d,group,pilot)
        assert spec[:,0].sum()<=base[:,0].sum()+2.e-9
        metrics.append(spec)
        cache["packet"+str(j)]=packet
        cache["which"+str(j)]=group
    q=np.stack(metrics,1)
    cache["risk"]=q[:,:,0]
    conditional=q/mass[:,None,None]
    strategies={k:np.eye(N)[first_min(conditional[:,:,j])] for k,j in
                zip(POLICY[:4],(0,2,3,4))}
    which=mass@strategies["Optimal"]
    strategies["Uniform"]=np.full((len(mass),N),1./N)
    strategies["Matched"]=np.broadcast_to(which,(len(mass),N))
    for j,name in enumerate(NAMES):strategies[name]=np.broadcast_to(np.eye(N)[j],(len(mass),N))
    assert tuple(strategies)==POLICY
    risks={name:policy(weight,q)for name,weight in strategies.items()}
    risks["Optimal"]["lower"]=float(q[:,:,1].min(1).sum())
    risks["Pilot"]=dict(zip(SCORE,base.sum(0).tolist()))
    out=[]
    for name,v in risks.items():
        p=mass@strategies[name] if name!="Pilot" else np.zeros(N)
        out.append(dict(gap=g,known=int(known),rule=name,truth=truth,
                        ratio=v["upper"]/truth,uncertainty=(v["upper"]-v["lower"])/truth,
                        **v,**{"p"+k:f for k,f in zip(NAMES,p.tolist())}))
    worst=max(r["uncertainty"] for r in out)
    assert min(r["uncertainty"]for r in out)>-1.e-12
    summary=dict(gap=g,known=int(known),atoms=len(d["w"]),pilots=len(first),worst=worst,
        packets=[len(cache["packet"+str(j)]) for j in range(N)],truth=truth,
        best_fixed=min((risks[n]["upper"]/truth,n) for n in NAMES),
        adaptive=risks["Optimal"]["upper"]/truth,pilot=risks["Pilot"]["upper"]/truth)
    print("integrated",summary,flush=True)
    return cache,out,summary

def example(d,idx):
    """Find an identical paid packet with unique path and ambiguous response."""
    best=-1.
    record=None
    for j,block in enumerate(idx):
        positions,group=tokens(d,block,False)
        paths=d["path"][positions][group]==d["path"]
        ok=np.bincount(group,weights=~paths)==0.
        order=group.argsort()
        ends=np.cumsum(np.bincount(group))
        for k in np.flatnonzero(ok&(np.bincount(group)>1)):
            rows=order[0 if not k else ends[k-1]:ends[k]]
            y=d["y"][rows]
            dist=rms(y[:,None,:]-y[None])
            if dist.max()<=best:continue
            a,b=rows[np.unravel_index(dist.argmax(),dist.shape)[0]],rows[np.unravel_index(dist.argmax(),dist.shape)[1]]
            assert np.array_equal(d["bits"][a,block],d["bits"][b,block])
            assert d["path"][a]==d["path"][b]
            best=float(dist.max())
            record=dict(action=NAMES[j],path=int(d["path"][a]),vector=VECTORS[d["path"][a]].tolist(),
                signs=d["sign"][[a,b]].tolist(),thresholds=d["tau"][[a,b]].tolist(),
                responses=d["y"][[a,b]].tolist(),distance=best,packet=(d["bits"][a,block]-.5).tolist())
    return record


def generate(dest,g):
    d,idx=census(g)
    cache,rows,info=summaries(g,d,idx,False)
    _,krows,kinfo=summaries(g,d,idx,True)
    assert kinfo["adaptive"]<=info["adaptive"]+1.e-7
    # Independent reconstruction of the observable columns from parameters.
    for j,block in enumerate(idx):
        obs=positions(design(g)[j])[d["path"]]>d["tau"][:,None]
        expected=(obs-.5)*d["sign"][:,None]
        assert np.array_equal(expected,cache["packet"+str(j)][cache["which"+str(j)]]-.5)
        assert np.array_equal(expected[:,:27],cache["initial"][cache["pilot"]]-.5)
    which=example(d,idx)
    print("same_packet",None if which is None else which["distance"],flush=True)
    h=ar.pack(dest/("prior%d.npz"%g),**cache,w=d["w"],y=d["y"])
    ar.put(dest/("census%d.json"%g),dict(summary=[info,kinfo],rows=rows+krows,cache=h,witness=which))
    print("completed",g,flush=True)


if __name__=="__main__":
    dest=Path(sys.argv[1])/FOLDER
    if sys.argv[2]=="check":
        residual=verify()
        ar.put(dest/"check.json",dict(error=residual))
        print("checked",residual)
    else:
        g=int(sys.argv[2])
        assert g in GAPS
        generate(dest,g)
