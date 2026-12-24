"""Two point and restricted-rank obstructions, apart from forecast accuracy.

No nearest case or alternate layout is supplied to a deployed answer.
All norms below are Euclidean RMS on observations or core components.
"""
from itertools import combinations
import numpy as np
from . import geometry as g
R,I=g.R,g.I
RADII=(0.,1.e-6,1.e-5,1.e-4,1.e-3,1.e-2,5.e-2)
CAPS=(0.,.1,1.,10.,100.,1000.)
PAIR=np.asarray(list(combinations(range(4),2)))
PAIR1=np.array([0,5])
IDENTITY=("full","moving","background","frozen","frozenMean","adjusted")
WEAK=("all","bottom25","top25")


def differences(mode):
    # Same innovation map as secant.changes. Keep all 75 columns even
    # where the temporal difference has no support.
    points=I.sites()[I.arrays()[mode]]
    mat=np.zeros((75,75))
    for i,(a,b,s)in enumerate(points):
        candidates=np.where((points[:,0]==a)&(points[:,1]==b)&(points[:,2]>s))[0]
        if len(candidates):
            j=candidates[points[candidates,2].argmin()]
            step=points[j,2]-s
            mat[i,i]=-1./np.sqrt(step)
            mat[j,i]=1./np.sqrt(step)
    return mat


def innovation(x,mat):
    # Select just the two nonzero entries per column.
    a=mat.argmax(axis=0)
    return (x[...,a]-x)*(-np.diag(mat))


def coordinates(x,mode):
    return g.contrast(innovation(x,differences(mode)))


def singular(u,v):
    # If ||L||<=K, then each singular direction incurs at least
    # (||a'V|| - K*s)_+ residual in RMS-normalized coordinates.
    assert len(u)==len(v) and u.shape[1:]==(3,75)and v.shape[1:]==(3,16)
    a,s,_=np.linalg.svd(u/np.sqrt(75.),full_matrices=False)
    r=np.sqrt(g.norm2(a.transpose(0,2,1)@(v/4.)))
    np.testing.assert_allclose((r*r).sum(1),g.norm2(v/4.).sum(1),atol=1.e-18,rtol=1.e-10)
    return s,r


def floor_table(x,y):
    out=[]
    target=g.contrast(y)
    for side,mode in enumerate(R.LAYOUTS):
        change=coordinates(x[side],mode)
        s,r=singular(change,target)
        for family,sl in g.QSL.items():
            # Treat tiny nonzero singular values as numerical near-nulls,
            # never as evidence of exact non-identification.
            for j in range(3):
                a,b=s[sl,j],r[sl,j]
                for k in CAPS:
                    low=np.maximum(b-a*k,0.)**2
                    out.append(dict(layout=mode,family=family,rank=j+1,cap=k,
                            exactZero=(a==0).sum(),nearNull=(a<=1.e-8*s[sl,0]).sum(),
                            p10=np.percentile(a,10),median=np.median(a),p90=np.percentile(a,90),
                            refEnergy=(b*b).sum(),floorEnergy=low.sum(),
                            fractionOfTotal=g.ratio(low.sum(),(r[sl]*r[sl]).sum())))
    return out


def match_edges(left,right,distance,sep,n):
    # Each edge used implies e_i + e_j >= |y_i-y_j| at the common
    # measurement midpoint. A simple disjoint matching therefore gives
    # a conservative robust MEAN RMSE lower bound without independence.
    # Picking large target separations first only tightens the bound.
    rows=[]
    for eps in RADII:
        ok=distance<=2.*eps
        choices=np.flatnonzero(ok)
        covered=np.zeros(n,bool)
        matched=[]
        for i in choices[np.argsort(-sep[ok],kind="mergesort")]:
            a,b=left[i],right[i]
            if not (covered[a]or covered[b]):
                covered[a]=covered[b]=True
                matched.append(i)
        used=np.unique(np.r_[left[ok],right[ok]])
        assert len(matched)*2==covered.sum()<=len(used)
        high=.5*sep[ok].max()if ok.any()else 0.
        rows.append(dict(radius=eps,cases=n,pairs=len(distance),overlap=int(ok.sum()),
             covered=len(used),maxFloor=high,matched=len(matched),
             meanFloor=sep[matched].sum()/n,
             medianPairFloor=np.median(sep[ok])*.5 if ok.any()else np.nan))
    return rows


def gaps(a,i,j):
    # Limit temporary memory on the 536-window stress trajectory.
    return np.concatenate([g.rms(a[i[b:b+2048]]-a[j[b:b+2048]])
                           for b in range(0,len(i),2048)])if len(i)else np.zeros(0)


def noise_table(x,y,mask):
    out=[]
    for i,policy in enumerate(g.POLICY):
        data=g.by_policy(mask,i,x[0],x[1]).astype(np.float64)
        for panel,s in g.ALLSL.items():
            n=s.stop-s.start
            if panel in g.PANEL:
                pairs={"withinPanel":np.stack(np.triu_indices(n,k=1),1)}
            else:
                seq=4*np.arange(n//4)[:,None,None]+PAIR[None]
                pairs={"withinQuartet":seq.reshape(-1,2),
                       "firstIntervention":seq[:,PAIR1].reshape(-1,2)}
            for test,edges in pairs.items():
                l,r=edges.T
                if i==0:
                    # Same strategy, same actual instrument. The pilot
                    # halfspaces are convex, so their midpoint induces
                    # the same follow-up. Mixed decisions are excluded.
                    good=mask[s][l]==mask[s][r]
                    l,r=l[good],r[good]
                d=gaps(data[s],l,r)
                u=gaps(y[s],l,r)
                for row in match_edges(l,r,d,u,n):
                    out.append(dict(policy=policy,panel=panel,comparison=test,
                               hold=g.rms(y[s]).mean(),**row))
    return out


def weak(x,selected):
    z=[innovation(a,differences(m))for m,a in zip(R.LAYOUTS,x)]
    result=[]
    for i in range(3):
        # For mixed quartets on pilot, there is no single difference
        # map. Use the common pilot only in that case.
        u=g.rms(g.contrast(g.by_policy(selected,i,*z)))
        if i==0:
            mixed=np.any(
                np.diff(selected.reshape(-1,4).astype(int),axis=1)!=0,axis=1)
            a=x[0,:,:8]-x[0,:,8:16]
            u[mixed]=g.rms(g.contrast(a))[mixed]
        result.append(u)
    return result


class Transfer:
    def __init__(self,x,y,mask):
        self.dy=g.contrast(y[g.LOOK:])
        self.strength=weak(x[:,g.LOOK:].astype(float),mask[g.LOOK:])
        self.cuts=np.empty((3,3,3,2))
        for i,u in enumerate(self.strength):
            for j,sl in enumerate(g.QSL.values()):
                self.cuts[i,j]=np.quantile(u[sl],(.25,.75),axis=0).T
        self.rows=[]
        self.bank=np.full((2,g.NS,3,g.G,3,len(IDENTITY)),np.nan)

    def add(self,rep,k,pred,action,factor,frozen=None):
        assert (frozen is None)==(k==0)
        p=pred[g.LOOK:]
        m=action[g.LOOK:]
        fields=dict(full=g.contrast(p),moving=g.contrast(m),
                    background=g.contrast(p-m),adjusted=g.contrast(p*factor[g.LOOK:,None]))
        np.testing.assert_allclose(fields["full"],fields["moving"]+fields["background"],
                                   rtol=1.e-10,atol=1.e-13)
        if k>0:
            fields["frozen"]=frozen
            fields["frozenMean"]=frozen.mean(1)
        t=self.dy
        base=g.norm2(t)
        for arm,v in fields.items():
            if v.ndim==3:
                v=v[:,None]
            res=g.norm2(v-t[:,None])
            energy=g.norm2(v)
            product=(v*t[:,None]).sum(-1)
            # Include every individual context. The mean of the four
            # maps is an extra diagnostic and cannot be deployed.
            if k>0:
                stat=res.mean(1).reshape(3,g.G,4,3).sum(2)
                self.bank[k-1,rep,:,:,:,IDENTITY.index(arm)]=stat
            for j,(family,s)in enumerate(g.QSL.items()):
                for h in range(3):
                    u=self.strength[k][s,h]
                    a,b=self.cuts[k,j,h]
                    for label,z in zip(WEAK,(np.ones(len(u),bool),u<=a,u>=b)):
                        c=base[s,h][z,None]
                        y=res[s,:,h][z]
                        d=product[s,:,h][z]
                        e=energy[s,:,h][z]
                        # No signed orientation for a zero change.
                        self.rows.append(dict(replicate=rep,policy=g.POLICY[k],
                           family=family,contrast=h+1,path=arm,strength=label,
                           quartets=int(z.sum()),contexts=v.shape[1],minInput=u[z].min(),
                           maxInput=u[z].max(),meanInput=u[z].mean(),
                           signal=c.mean(),error=y.mean(),power=e.mean(),cross=d.mean(),
                           gain=g.ratio(d.mean(),c.mean()),skill=g.points(y.mean(),c.mean()),
                           aligned=g.ratio(d.mean(),np.sqrt(e.mean()*c.mean())),
                           correct=(d>0).mean(),hit=(y<c).mean(),ties=(y==c).mean()))

    def finish(self,path):
        g.table(path/"transfer.csv",self.rows)
        g.array(path/"actions.npy",self.bank)
        return ["transfer.csv","actions.npy"]


def obstructions(path,x,y,mask):
    g.table(path/"ambiguity.csv",noise_table(x,y,mask))
    g.table(path/"rank.csv",floor_table(x[:,g.LOOK:].astype(float),y[g.LOOK:]))
    return ["ambiguity.csv","rank.csv"]
