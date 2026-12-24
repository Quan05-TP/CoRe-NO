"""Infer the value of an action and the structure of its transfer errors.

This module does not learn a decision from the challenges. Input fields and
outcomes are consumed only after all 8 replicates have been committed.
"""
import numpy as np
from continuum25 import reliability as B, pathwise as D
from . import score as S, evidence as E
G,R,I,P,X,Q=S.G,S.R,S.I,S.P,S.X,S.Q
N,L=S.N,S.L
PUBLIC=S.PUBLIC
NO_SEED="finite"
KEYS=(*P.ALL,NO_SEED)
KEEP=tuple(dict.fromkeys([P.NOMINEE,*["Observer."+k for k in
          ("NoPhase","NoBand","Wrong","NoTransport","Ablate","NoClock","NoPair")
            if "Observer."+k in P.ALL],"Strong.Symmetric","Strong.Intensive",R.H.BUS]))
METRICS=("truth","pred","error","last_truth","last_error","q_real","q_truth","q_pred",
         "q_error","path_real","path_mass")
COLS=[D.INDEX[k]for k in METRICS]
ACT=("raw","adjusted")
LABELS=tuple([(panel,arm,region) for panel in S.ALLSL for arm in ACT for region in B.REGIONS]+
             [(k,"signed",tag) for k in I.FAMILIES for tag in B.SIGNS])
AUX=("curve","raw_brier","sign_brier","paths","deep","support","finite","diff","traffic","risk","law","pace")
FILES=tuple(k+".npy"for k in AUX)
# Undefinable ratios, including AUC for a one-label set, are stored
# separately as a bit mask. Never use a pseudocount to make them defined.
CURVE=8+B.CALIBRATION*3+len(B.CHECK)*4
SUP=("n","radius","trust","factor","hold","raw","adjusted","better","worse","hit","rawHit")
BITS=("all","inside","outside")


def packrow(p,e,b):
    t,c,r,s=B.rankstats(p,e,b)
    raw=np.r_[t,c.ravel(),r.ravel()]
    a=np.isfinite(raw)
    assert len(raw)==CURVE and not np.isinf(raw).any()
    return np.stack([np.where(a,raw,0.),a]),s


def dist(shape):
    return np.full(shape,np.nan)


def sumcount(row):
    return row.sum(0)


class Observer:
    def __init__(self,cases,ext):
        self.s=cases
        self.mask=cases.mask
        self.reference=D.split(D.rays(ext))
        self.paths=np.zeros((L,len(KEYS),3,3,5,len(D.FIELDS)))
        self.deep=dist((N,len(KEEP),3,PUBLIC,len(COLS)))
        self.curve=dist((L,N,len(LABELS),len(B.MODELS),2,CURVE))
        self.raw_brier=dist((N,PUBLIC,5,4))
        self.sign_brier=dist((N,3,S.NF,3,4))
        self.support=np.zeros((L,len(S.ALLSL),len(BITS),len(SUP)))
        self.finite=dist((L,N,PUBLIC))
        self.diff=dist((L,N,3,S.NF,3))
        self.risk=dist((N,PUBLIC,5,5,3))
        self.law=dist((N,PUBLIC,*E.W))
        self.ext=np.asarray(ext,dtype=float)
        self.pace=dist((N,PUBLIC,6))
        self.traffic=np.array([cases.mask[s].sum()for s in S.ALLSL.values()])
        self.done=np.zeros((N,len(KEYS)),int)

    def track(self,arm,i,pair,key):
        j=KEYS.index(arm)
        assert not self.done[i,j]
        self.done[i,j]+=1
        pred=[D.split(D.rays(p[key])) for p in pair]
        for band in range(3):
            v=[D.moments(self.reference[band],z[band])for z in pred]
            for k in range(L):
                m=G.by_policy(self.mask[:PUBLIC],k,*v)
                if k==0 and arm in KEEP:
                    self.deep[i,KEEP.index(arm),band]=m[:,3:].mean(1)[:,COLS]
                if band==0:
                    d=D.INDEX
                    rhs=m[:,:,d["dc_error"]]+m[:,:,d["ny_error"]]+m[:,:,d["q_error"]]*.125
                    np.testing.assert_allclose(rhs,m[:,:,d["error"]],rtol=2.e-10,atol=1.e-21)
                    core=self.finite[k,i] if arm==NO_SEED else self.s.field[k,i,:,S.U.index(arm+".raw")]
                    np.testing.assert_allclose(core**2,m[:,3:,d["last_error"]].mean(1),
                                               rtol=2.e-10,atol=1.e-21)
                for a,panel in enumerate(X.PANEL):
                    self.paths[k,j,a,band]+=m[X.CUT[panel]].mean(0)/N

    def chance(self,k,i,raw,features,logits):
        y=self.s.y
        h=np.sqrt(self.s.h)
        factor,radius,trust=features[:,:3].T
        np.testing.assert_allclose(trust,np.maximum(radius,1.)**-2,rtol=1.e-10,atol=1.e-15)
        adj=raw*factor[:,None]
        a,b=[np.sqrt(G.region_power(p-y))for p in (raw,adj)]
        head=B.logistic(logits)
        if k==0:
            for j in range(5):
                u=self.risk[i,:,:,j]
                u[:,:,0]=features[:PUBLIC,29+5*j:34+5*j]
                u[:,:,1]=a[:PUBLIC]
                u[:,:,2]=h[:PUBLIC]
        fixed=np.full_like(head[:,:5],.5)
        for l,(panel,sl)in enumerate(S.ALLSL.items()):
            stats=np.stack([np.ones(len(raw)),radius,trust,factor,h[:,0],a[:,0],b[:,0],
                            b[:,0]<a[:,0],b[:,0]>a[:,0],b[:,0]<h[:,0],a[:,0]<h[:,0]],1)[sl]
            for r,ids in enumerate((np.ones(len(stats),bool),radius[sl]<=1.,radius[sl]>1.)):
                self.support[k,l,r]+=stats[ids].sum(0)
            for action,d,m in (("raw",a,13),("adjusted",b,3)):
                probs=[features[:,m:m+5],head[:,:5],features[:,m+5:m+10],fixed]
                for t,tag in enumerate(B.REGIONS):
                    u=LABELS.index((panel,action,tag))
                    for z,pr in enumerate(probs):
                        row,brier=packrow(pr[sl,t],d[sl,t],h[sl,t])
                        self.curve[k,i,u,z]=row
                        if k==0 and panel in X.PANEL and action=="raw":
                            self.raw_brier[i,sl,t,z]=brier
        # Four distinct probability forecasts of a single event.
        # Average their scores, not their probabilities or actions.
        c=G.contrast(raw[PUBLIC:])
        er=G.rms(c-self.s.first)
        norm=G.rms(self.s.first)
        pred=[features[:,23:26],head[:,6:9],features[:,26:29],fixed[:,:3]]
        for l,name in enumerate(I.FAMILIES):
            sl=slice(l*Q.NFILE*8,(l+1)*Q.NFILE*8)
            for j,tag in enumerate(B.SIGNS):
                u=LABELS.index((name,"signed",tag))
                for z,pr in enumerate(pred):
                    v=pr[PUBLIC:,j].reshape(-1,4)[sl]
                    row,brier=packrow(v.ravel(),np.repeat(er[sl,j],4),np.repeat(norm[sl,j],4))
                    self.curve[k,i,u,z]=row
                    if k==0:
                        self.sign_brier[i,l,:,j,z]=brier.reshape(Q.NFILE,32).mean(1)

    def add(self,arm,i,pair):
        self.track(arm,i,pair,"strip")
        if arm!=P.NOMINEE:
            return
        for k in range(L):
            take=lambda name:S.join(pair,self.mask,name,k)
            z=take("base")-self.s.y
            self.finite[k,i]=G.rms(z[:PUBLIC])
            self.diff[k,i]=S.parts(z[PUBLIC:]).sum(2)
            self.chance(k,i,take("deep"),take("features"),take("logits"))
        self.track(NO_SEED,i,pair,"baseline")
        act=lambda key:S.join(pair,self.mask,key,0)
        law=act("law")
        t=law[:,-1]
        assert ((t>=0.)&(t<=1.)).all()
        strip=act("strip")
        raw=act("baseline")
        self.law[i]=E.assess(self.ext,raw,law)
        y=self.s.y[:PUBLIC]
        self.pace[i]=np.column_stack((t,law[:,-2],law[:,-3],G.rms(y),
                                  G.rms(raw[:,I.CORE]-y),G.rms(strip[:,I.CORE]-y)))

    def save(self,folder):
        assert (self.done==1).all()
        assert np.array_equal(self.traffic,np.array([self.mask[s].sum()for s in S.ALLSL.values()]))
        assert (self.raw_brier>=0).all() and (self.raw_brier<=1).all()
        assert (self.sign_brier>=0).all() and (self.sign_brier<=1).all()
        for k in AUX:
            G.array(folder/(k+".npy"),getattr(self,k))
