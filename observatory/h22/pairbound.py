"""Finite-sample obstructions from compatible sensor reports.

Post-publication geometry diagnostics. No modeling or fitting. For a
collection of hidden worlds and measurement uncertainty sets, lower
bound the worst-perturbed mean vector RMSE. A valid dual certificate
is checked even if the linear solver gives an approximate answer.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

LEVELS=(0.,.001,.01,.05,.10,.25,.50,.75,1.)
COORDS=("physical","standardized")

def magnitude(x):
    return np.linalg.norm(np.asarray(x,dtype=np.float64),axis=-1)/np.sqrt(x.shape[-1])

def world(x,y,coords):
    x=np.asarray(x,dtype=np.float64)
    y=np.asarray(y,dtype=np.float64)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y)or len(x)<2:
        raise ValueError("rows")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("finite")
    centered=x-x.mean(1,keepdims=True)
    # Same RMS floor as the readers in h15.source.norm.
    s=magnitude(centered).clip(1.e-8)
    if coords=="physical":
        # Sensor errors of RMS at most rho times the native centered
        # signal RMS. Any action that sees the reported entries is eligible.
        return x,y,s,np.ones(len(s))
    if coords=="standardized":
        # Deliberately stronger restriction on the reader. It sees
        # only a possibly noisy z, returns a(z) scaled by the TRUE s.
        return centered/s[:,None],y/s[:,None],np.ones(len(s)),s
    raise ValueError("coordinates")

def incidence(i,j,n):
    m=len(i)
    return coo_matrix((np.ones(2*m),(np.r_[i,j],np.tile(np.arange(m),2))),
                      shape=(n,m)).tocsr()

def dual(i,j,gap,w):
    """Maximize the packed distance under vertex capacity w."""
    if len(i)==0:return 0.,np.zeros(0),0.
    if (w<=0).any()or (gap<0).any():raise ValueError("weights")
    a=incidence(i,j,len(w))
    # Express every covering variable in original response units.
    # Scaling each constraint by the smaller endpoint scale keeps all
    # coefficients at most one, even for almost constant exterior traces.
    m=np.minimum(w[i],w[j])
    length=gap*m
    sg=length.max()
    if sg==0:return 0.,np.zeros(len(i)),0.
    c=a.multiply((1./w)[:,None]).multiply(m[None,:]).tocsr()
    u=np.ones(len(w))
    # Solve the covering problem. It has one variable per world,
    # while the packing can have tens of thousands of edges.
    opt=linprog(u,A_ub=-c.T,b_ub=-length/sg,bounds=(0.,None),method="highs",
                options={"primal_feasibility_tolerance":1e-9,
                         "dual_feasibility_tolerance":1e-9})
    if not opt.success:raise RuntimeError(opt.message)
    z=np.maximum(-opt.ineqlin.marginals,0.)*m
    scale=max(1.,np.max((a@z)/w))
    z/=scale*(1.+2.e-12)
    if (a@z>w).any():raise ArithmeticError("dual infeasible")
    # Also check an upper bound on this relaxation (not on true risk).
    b=opt.x.clip(0.)*sg
    b+=max(0.,(length-c.T@b).max())*1.0000001
    lo=float(gap@z)
    hi=float(b.sum())
    if lo>hi+1e-11*max(1.,hi)or (hi-lo)>1e-6*max(hi,sg):
        raise ArithmeticError(("solution",lo,hi))
    return lo,z,hi

def pairs(x,y,clusters,coords):
    xx,yy,r,s=world(x,y,coords)
    if len(clusters)!=len(x):raise ValueError("groups")
    i,j=np.triu_indices(len(x),1)
    ok=clusters[i]!=clusters[j]
    if not ok.any():raise ValueError("one cluster")
    gap=pdist(yy)/np.sqrt(yy.shape[1])
    distance=pdist(xx)/np.sqrt(xx.shape[1])
    radius=distance/(r[i]+r[j])
    i,j,radius,gap=(v[ok]for v in (i,j,radius,gap))
    return i,j,radius,gap,s,magnitude(y)

def nearest(i,j,radius,n):
    """Every unit points to one geometrically closest other cluster."""
    a,b,d=np.r_[i,j],np.r_[j,i],np.tile(radius,2)
    k=np.lexsort((b,d,a))
    keep=k[np.r_[True,a[k][1:]!=a[k][:-1]]]
    if not np.array_equal(a[keep],np.arange(n)):raise ValueError("isolated point")
    return b[keep],keep%len(i)

def profile(x,y,clusters,coords,tag,levels=LEVELS):
    n=len(x)
    i,j,radius,gap,s,zero=pairs(x,y,clusters,coords)
    if zero.sum()<=0:raise ValueError("no motion")
    neighbor,edges=nearest(i,j,radius,n)
    costs=gap[edges]*np.minimum(s,s[neighbor])
    totals=zero+zero[neighbor]
    severity=np.divide(costs,totals,out=np.zeros(n),where=totals>0)
    if severity.max()>1.+1e-9:raise ArithmeticError("geometry")
    q=np.argsort(radius[edges],kind="stable")
    inner=q[:max(1,n//10)]
    close=dict(**tag,coordinates=coords,n=n,groups=len(np.unique(clusters)),
        pairs=len(radius),smallest=radius.min(),nearest_median=np.median(radius[edges]),
        nearest_p10=np.quantile(radius[edges],.1),nearest_p90=np.quantile(radius[edges],.9),
        paired_median=np.median(severity),closest_decile_gap=np.median(severity[inner]),
        closest_decile_max=severity[inner].max(),
        severe_fraction=np.mean(severity>=.9))
    curve=[]
    witnesses=[]
    for eps in levels:
        keep=radius<=eps
        a,b,delta=i[keep],j[keep],gap[keep]
        low,z,high=dual(a,b,delta,s)
        if low>zero.sum()*(1.+1.e-8):raise ValueError("worse than zero")
        mult=np.minimum(s[a],s[b])
        den=zero[a]+zero[b]
        miss=np.divide(delta*mult,den,out=np.zeros(len(a)),where=den>0)
        k=None if not len(a)else int(np.argmax(miss))
        thresholds=radius[keep]
        curve.append(dict(**tag,coordinates=coords,radius=eps,n=n,edges=len(a),
            touched=len(np.unique(np.r_[a,b])),active=int((z>0.).sum()),
            lower=low/n,packing_upper=high/n,hold=zero.mean(),
            fraction=low/zero.sum(),worst_pair=0. if k is None else miss[k]))
        # Anonymous sample offsets within this panel, used after publication only.
        for l in np.flatnonzero(z>0.):
            witnesses.append(dict(**tag,coordinates=coords,radius=eps,i=int(a[l]),j=int(b[l]),
                threshold=thresholds[l],dual=z[l],gap=delta[l],
                capacity_i=s[a[l]],capacity_j=s[b[l]]))
    if np.any(np.diff([u["fraction"] for u in curve])< -1.e-7):
        raise ArithmeticError("nonmonotone ambiguity")
    return close,curve,witnesses,neighbor,radius[edges]

def decision(y,p,cal,near,edge_radius,tag):
    """Characterization on clean reports only. No noise-robust claim."""
    gain=magnitude(y)-magnitude(y-p)
    useful=gain>0.
    prob=cal[:,0]
    same=useful==useful[near]
    mismatch=np.abs(prob-prob[near])
    actual=useful.astype(float)-useful[near].astype(float)
    predicted=prob-prob[near]
    severe=~same
    out=[]
    for k in (10,50,100):
        rows=np.argsort(edge_radius,kind="stable")[:max(1,len(y)*k//100)]
        d=rows[severe[rows]]
        risk=magnitude(y-p)
        hold=magnitude(y)
        denom=hold[rows].sum()
        def rel(a):return 100.*(1.-a[rows].sum()/denom)if denom>0 else None
        out.append(dict(**tag,pct=k,rows=len(rows),positive=useful[rows].mean(),
            disagree=severe[rows].mean(),high_conflict=np.mean(severe[rows]&
            (prob[rows]>.75)&(prob[near[rows]]>.75)),prob_difference=mismatch[rows].mean(),
            rank=(np.sign(actual[d]*predicted[d]).mean()+1)*.5 if len(d)else None,
            gain=rel(risk),release=rel(np.where(prob>.5,risk,hold)),brier=np.mean(
                (prob[rows]-useful[rows])**2)))
    return out

def geometry(x,y,groups,mode,selector):
    close=[]
    risk=[]
    certificates=[]
    matches={}
    for name,v in groups.items():
        if len(v)<2:continue
        u=v.ravel()
        traces=x[u][:,selector]
        clusters=np.repeat(np.arange(len(v)),v.shape[1])
        for coords in COORDS:
            record,curve,edges,near,d=profile(traces,y[u],clusters,coords,
                                            dict(layout=mode,panel=name))
            close.append(record)
            risk.extend(curve)
            certificates.extend(edges)
            matches[name,coords]=(near,d)
    return close,risk,certificates,matches

def assess(root,x,y,groups,out,nominee):
    from . import compare as B,select as D,tournament as T
    closest,risks,edges,calls=[],[],[],[]
    for mode in B.MODES:
        a,b,c,matches=geometry(x,y,groups,mode,B.H.S.IDS[mode])
        closest+=a
        risks+=b
        edges+=c
        for arm in dict.fromkeys((nominee,*D.SCREEN)):
            for seed in B.SEEDS:
                f=root/"trial"/(D.name(seed,mode,arm)+".npz")
                with np.load(f,allow_pickle=False)as z:
                    p=z["pred"].astype(float)
                    cal=z["cal"].astype(float)
                for (name,coords),(near,radius)in matches.items():
                    i=groups[name].ravel()
                    calls.extend(decision(y[i],p[i],cal[i],near,radius,
                        dict(layout=mode,panel=name,coordinates=coords,arm=arm,seed=seed)))
    T.table(out/"neighbors.csv",closest)
    T.table(out/"ambiguity.csv",risks)
    T.table(out/"conflicts.csv",calls)
    if edges:T.table(out/"witnesses.csv",edges)

def score(root,pin,out,work):
    from . import tournament as T
    x,y,groups,_,_,names=T.evidence(root,pin,out,work)
    assess(root,x,y[:,T.P.CENTER],groups,out,names[0])

def dev(sim,out):
    from . import bank as B
    import csv
    def table(path,values):
        with path.open("x",newline="",encoding="utf8")as f:
            w=csv.DictWriter(f,list(values[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(values)
    out.mkdir(exist_ok=False)
    sets=B.dev(sim)
    frames={k:np.arange(len(a))[:,None] for k,a in sets.items()}
    anchor=0
    for k,a in sets.items():
        frames[k]+=anchor
        anchor+=len(a)
    # The archived preview lacks a raw simulation identifier for each
    # row. Allow unrestricted pairings here and make no sampling claim.
    x=np.vstack(list(sets.values()))
    rows,curve,edges=[],[],[]
    for mode in B.MODES:
        a,b,c,_=geometry(x[:,:124],x[:,124:],frames,mode,B.geometry(mode)[1])
        rows+=a
        curve+=b
        edges+=c
    table(out/"neighbors.csv",rows)
    table(out/"ambiguity.csv",curve)
    if edges:table(out/"witnesses.csv",edges)

if __name__=="__main__":
    if sys.argv[1]=="dev":dev(*map(Path,sys.argv[2:]))
    elif sys.argv[1]=="score":
        score(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
    else:raise ValueError("command")
