"""How well can one estimate *predictive* recoverability from one history?

The binary event is a strict loss decrease for a frozen action. Evaluate
all probability forecasts against the very same event. Aggregate reliability
bins over seeds, compute discrimination and risk-retention within each seed.
Companion rows supply a label only for the signed tests.
"""
from collections import defaultdict
import numpy as np
from . import geometry as g
R=g.R
REGIONS=("central","row0col0","row0col1","row1col0","row1col1")
SIGNS=("first","second","interaction")
MODELS=("calibrated","head","source","half")
PROBES=("head","half")
CHECK=(.1,.25,.50,.75,.90,1.)
CALIBRATION=10


def logistic(x):
    a=np.exp(-np.abs(x))
    return np.where(x>=0,1./(1.+a),a/(1.+a))


def rankstats(p,loss,base):
    # p, loss, base aligned per scalar event. Scores may all be tied.
    p=np.asarray(p,dtype=float).reshape(-1)
    v=np.asarray(loss,dtype=float).reshape(-1)
    b=np.asarray(base,dtype=float).reshape(-1)
    assert len(p)==len(v)==len(b)>0 and p.min()>=0. and p.max()<=1.
    y=(v<b).astype(float)
    order=np.argsort(p,kind="mergesort")
    z=p[order]
    cuts=np.r_[0,np.flatnonzero(z[:-1]!=z[1:])+1,len(z)]
    # Do pair counting by entire tie groups, giving a half credit.
    c=np.stack((y,v,b))[:,order]
    q=np.zeros((3,len(cuts)))
    q[:,1:]=np.add.reduceat(c,cuts[:-1],axis=1)
    d=np.diff(cuts)
    pos=q[0,1:]
    neg=d-pos
    ok=pos.sum()
    auc=g.ratio(pos@(np.cumsum(neg)-.5*neg),ok*(len(p)-ok))
    # A tie group crossing a cutoff receives the same fractional weight.
    w=np.zeros_like(q)
    w[:,1:]=np.cumsum(q[:,:0:-1],axis=1)
    n=np.asarray(CHECK)*len(y)
    edge=len(p)-cuts[::-1]
    j=np.searchsorted(edge,n,side="left")
    f=(n-edge[j-1])/(edge[j]-edge[j-1])
    curve=w[:,j-1]+f*(w[:,j]-w[:,j-1])
    rate,err,ref=curve/n
    keep=np.stack([rate,err,ref,g.points(err,ref)],1)
    bucket=np.minimum(np.asarray(p*CALIBRATION,int),CALIBRATION-1)
    count=np.bincount(bucket,minlength=CALIBRATION)
    psi=np.bincount(bucket,p,minlength=CALIBRATION)
    labels=np.bincount(bucket,y,minlength=CALIBRATION)
    bins=np.stack((count,psi,labels),1)
    score=np.square(p-y)
    out=np.array([len(y),y.mean(),p.mean(),score.mean(),np.abs(psi-labels).sum()/len(p),
                  auc,(v==b).mean(),np.unique(z).size])
    return out,bins,keep,score


def average(q):
    t=np.asarray(q,dtype=np.float64)
    mask=np.isfinite(t)
    return g.ratio(np.where(mask,t,0).sum(0),mask.sum(0))


class Calibration:
    def __init__(self,y):
        self.y=y
        self.ref=g.region_power(y)
        self.dy=g.contrast(y[g.LOOK:])
        self.info=defaultdict(list)
        self.quality=defaultdict(list)
        self.cal=np.full((g.NS,g.LOOK,len(REGIONS),len(MODELS)),np.nan)
        self.signed=np.full((g.NS,3,g.G,3,len(PROBES)),np.nan)

    def add(self,rep,k,raw,features,logits):
        policy=g.POLICY[k]
        p=raw*features[:,0:1]
        base=np.sqrt(self.ref)
        loss=np.sqrt(g.region_power(p-self.y))
        a=features[:,1]
        trust=features[:,2]
        # Independent numerical check on the source-only support law.
        np.testing.assert_allclose(trust,np.maximum(1.,a)**(-2),rtol=1.e-10,atol=1.e-15)
        head=logistic(logits)
        prob=features[:,3:8],head[:,:5],features[:,8:13],np.full_like(head[:,:5],.5)
        for panel,s in g.ALLSL.items():
            err,ref=loss[s,0],base[s,0]
            uncorrected=g.rms(raw[s]-self.y[s])
            for status,selected in (("all",np.ones(len(ref),bool)),("inside",a[s]<=1.),
                                    ("outside",a[s]>1.)):
                z=selected
                row=[z.sum(),len(z),a[s][z].sum(),trust[s][z].sum(),features[s,0][z].sum(),
                     ref[z].sum(),uncorrected[z].sum(),err[z].sum(),(err[z]<uncorrected[z]).sum(),
                     (err[z]>uncorrected[z]).sum(),(err[z]<ref[z]).sum(),(uncorrected[z]<ref[z]).sum()]
                self.quality[policy,panel,status].append(row)
            for j,region in enumerate(REGIONS):
                for h,(name,v)in enumerate(zip(MODELS,prob)):
                    t,b,r,score=rankstats(v[s,j],loss[s,j],base[s,j])
                    self.info[policy,panel,"field",region,name].append((t,b,r))
                    if k==0 and panel in g.PANEL:
                        self.cal[rep,s,j,h]=score
        # Every sibling forecasts the event on its own. The observed
        # quartet outcome is copied only for evaluating the four logits.
        d=g.contrast(raw[g.LOOK:])
        b=g.rms(self.dy)
        e=g.rms(d-self.dy)
        pp=head[g.LOOK:,6:9].reshape(g.J,4,3)
        for i,family in enumerate(g.FAMILY):
            s=g.QSL[family]
            for j,sign in enumerate(SIGNS):
                for h,name in enumerate(PROBES):
                    v=pp[s,:,j].ravel()
                    t,q,r,score=rankstats(v if h==0 else np.full_like(v,.5),
                            np.repeat(e[s,j],4),np.repeat(b[s,j],4))
                    self.info[policy,family,"signedRaw",sign,name].append((t,q,r))
                    if k==0:
                        self.signed[rep,i,:,j,h]=score.reshape(g.G,16).mean(1)


    def finish(self,folder,tag):
        rows,bins,curve,comp=[],[],[],[]
        for (policy,panel,event,region,forecaster),lines in self.info.items():
            assert len(lines)==g.NS
            v,z,r=map(np.stack,zip(*lines))
            assert np.unique(v[:,0]).size==1
            info=dict(budget=tag,policy=policy,panel=panel,event=event,
                      region=region,forecaster=forecaster)
            n,y,p,s,e,a,t,w=average(v)
            a1=z.sum(0)
            assert a1[:,0].sum()==n*g.NS
            rows.append(dict(**info,rowsPerSeed=int(n),hit=y,p=p,brier=s,ece=e,auroc=a,
                 defined=int(np.isfinite(v[:,5]).sum()),ties=t,distinct=w,
                 pooledECE=np.abs(a1[:,1]-a1[:,2]).sum()/a1[:,0].sum()))
            for j,(count,f,h)in enumerate(a1):
                bins.append(dict(**info,lower=j/CALIBRATION,upper=(j+1)/CALIBRATION,
                                 predictions=int(count),forecast=g.ratio(f,count),observed=g.ratio(h,count)))
            for f,(freq,mse,ref,skill)in zip(CHECK,average(r)):
                curve.append(dict(**info,coverage=f,hit=freq,rmse=mse,hold=ref,
                                  skill=g.points(mse,ref),meanSeedSkill=skill))
        for (policy,panel,status),lines in self.quality.items():
            assert len(lines)==g.NS
            n,total,d,t,f,b,u,p,helped,hurt,ok,old=np.sum(lines,0)
            comp.append(dict(budget=tag,policy=policy,panel=panel,subset=status,
                            predictions=int(n),fraction=n/total,distanceRatio=g.ratio(d,n),
                            trust=g.ratio(t,n),factor=g.ratio(f,n),hold=g.ratio(b,n),
                            raw=g.ratio(u,n),adjusted=g.ratio(p,n),rawSkill=g.points(u,b),
                            adjustedSkill=g.points(p,b),better=g.ratio(helped,n),
                            worse=g.ratio(hurt,n),rawHit=g.ratio(old,n),hit=g.ratio(ok,n)))
        data={"recovery.csv":rows,"bins.csv":bins,"retained.csv":curve,"support.csv":comp}
        for k,v in data.items():
            g.table(folder/k,v)
        g.array(folder/"brier.npy",self.cal)
        g.array(folder/"brier_sign.npy",self.signed)
        return [*data,"brier.npy","brier_sign.npy"]
