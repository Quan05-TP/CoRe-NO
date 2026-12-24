"""Paired two-way case and seed bootstrap, stratified by test panel.

Row zero is the observed estimate. Rows 1 to 8 are the individual
training replicates, paired by ordinal for the historical control.
Subsequent rows are draws with replacement. All models, all policies
and both clocks see the same random weights for a given panel. The
first three primary external panels are independent in the case axis.
"""
import numpy as np
from . import geometry as g
R=g.R
DRAWS=10000
START=1+g.NS
CHUNK=256
BASE=25241205
DESCRIPTIVE=("Porous","FilterDNS")
EXTERNAL=R.prescribed(True)
INTERNAL=R.prescribed(False)
RAW=EXTERNAL.index(R.RAW)
NOM=EXTERNAL.index(R.PRIMARY)
HOLD=EXTERNAL.index("Hold")
assert (RAW,NOM,HOLD)==(0,1,88)and EXTERNAL[:len(INTERNAL)]==INTERNAL
UNIT=tuple((*g.PANEL,*g.FAMILY))


def multiplicity(rng,n,draws):
    d=rng.integers(0,n,size=(draws,n),dtype=np.int64)
    d+=n*np.arange(draws)[:,None]
    return np.bincount(d.ravel(),minlength=draws*n).reshape(draws,n).astype(float)


def collapse(v,groups):
    # Preserve case weighting for unequal clusters. Group sizes enter
    # both numerator and normalizer of the resampled mean.
    assert v.shape[1]==len(groups)
    groups=np.array(groups)
    n=int(groups.max()+1)
    count=np.bincount(groups)
    assert np.all(count>0)
    if np.array_equal(groups,np.arange(n)):
        return v,count
    a=np.zeros((n,v.shape[0],v.shape[-1]),float)
    np.add.at(a,groups,v.transpose(1,0,2))
    return a.transpose(1,0,2),count


def generator(panel,groups,draws=DRAWS):
    assert panel not in DESCRIPTIVE and panel in UNIT
    r1=np.random.default_rng(BASE)
    r2=np.random.default_rng(BASE+19*(UNIT.index(panel)+1))
    n=int(groups.max()+1)
    for first in range(0,draws,CHUNK):
        b=min(CHUNK,draws-first)
        yield first,multiplicity(r1,g.NS,b),multiplicity(r2,n,b)


def distribution(v,panel,groups,draws=DRAWS):
    # [training replicate, window or independent file, metric]
    assert v.ndim==3 and v.shape[:2]==(g.NS,len(groups))and np.isfinite(v).all()
    draws=0 if panel in DESCRIPTIVE else draws
    out=np.empty((START+draws,v.shape[-1]),np.float64)
    out[1:START]=v.mean(1,dtype=np.float64)
    out[0]=out[1:START].mean(0)
    if draws:
        data,count=collapse(v,groups)
        a=np.ascontiguousarray(data.reshape(-1,v.shape[-1]),dtype=np.float64)
        for j,s,c in generator(panel,groups,draws):
            w=(s[:,:,None]*c[:,None,:]).reshape(len(s),-1)
            denom=(c*count).sum(1)*g.NS
            out[START+j:START+j+len(s)]=(w@a)/denom[:,None]
    return out


def interval(v):
    if len(v)<=START:
        return np.nan,np.nan
    return np.percentile(v[START:],(2.5,97.5),axis=0)


def proportions(v):
    # Array [replicate, independent-unit-or-window, method].
    t=v[:,:,HOLD]
    assert np.array_equal(t,np.broadcast_to(t[:1],t.shape))
    return (v<t[...,None]).mean((0,1)),(v==t[...,None]).mean((0,1))


def envelope_map(names):
    refs=set(R.REF)
    rival=[k for k in names if k not in (R.PRIMARY,R.RAW)]
    fixed={"strong":lambda k:k.startswith("Strong."),
           "reference":lambda k:k.startswith("Reference."),
           "trace":lambda k:k.startswith("Trace"),
           "analytical":lambda k:k in refs,
           "sameBudget":lambda k:k in R.READERS and not k.startswith("Response."),
           "sameAll":lambda k:k in R.READERS,
           "nonResponse":lambda k:k in refs or (k in R.READERS and not k.startswith("Response.")),
           "response":lambda k:k.startswith("Response."),
           "current":lambda k:k in INTERNAL,
           "broad":lambda k:True}
    if names==EXTERNAL:
        fixed["historical"]=lambda k:k.startswith("H24.")
    return {tag:np.array([names.index(k)for k in rival if f(k)])for tag,f in fixed.items()}


def gains(a,b):
    # Skill points and percentage relative reduction are not identical.
    return 100.*(b-a),g.points(a,b)


def difference(a,b):
    point,pct=gains(a,b)
    lo,hi=interval(point)
    low,high=interval(pct)
    allwins=point[1:START]>0
    return dict(primaryRisk=a[0],opponentRisk=b[0],gain=point[0],lo=lo,hi=hi,
             reduction=pct[0],relLo=low,relHi=high,wins=int(allwins.sum()),
             least=point[1:START].min(),stable=int(lo>0 and allwins.all()))


class Comparisons:
    def __init__(self):
        self.envelope=[]
        self.pairs=[]
        self.seeds=[]
        self.winners=[]
        self.ablation=[]
        self.family=[]
        self.field=[]
        self.internal=[]
        self.bygroup=[]
        self.details=[]

    def record(self,meta,risk,names):
        # Always compare the declared primary with each unaltered entry,
        # including its raw control. Keep ties in the scores.
        for j,k in enumerate(names):
            q=risk[:,j]
            a,b=interval(100*(1.-q))
            panel=dict(**meta,reader=k,skill=100.*(1.-q[0]),skillLo=a,skillHi=b)
            self.pairs.append(dict(**panel,**difference(risk[:,NOM],q)))
            self.seeds.append(dict(**meta,reader=k,**{
                "r%d"%i:float(m)for i,m in enumerate(q[1:START])}))

    def compare(self,meta,risk,names,multi=None):
        self.record(meta,risk,names)
        for label,cols in envelope_map(names).items():
            assert len(cols)
            # In each bootstrap draw allow a different comparator. Same
            # re-selection in each of the matched-replicate checks.
            local=risk[:,cols]
            j=local[0].argmin()
            best=local.min(1)
            self.envelope.append(dict(**meta,envelope=label,count=len(cols),
                  choice="one",reader=names[cols[j]],equals=int((local[0]==best[0]).sum()),
                  **difference(risk[:,NOM],best)))
            if len(local)>START:
                t=local[START:]==best[START:,None]
                mass=(t/t.sum(1,keepdims=True)).mean(0)
                for i in np.flatnonzero(mass>0):
                    self.winners.append(dict(**meta,envelope=label,reader=names[cols[i]],
                                             fraction=mass[i]))
            if multi is not None:
                minima=[x[:,cols].min(1)for x in multi]
                opponent=sum(w*v for w,v in zip(R.WT,minima))
                who=" | ".join(names[cols[x[0,cols].argmin()]]for x in multi)
                assert np.all(opponent<=best+1.e-12*np.maximum(1.,np.abs(best)))
                self.envelope.append(dict(**meta,envelope=label,count=len(cols),
                   choice="perPanel",reader=who,equals="",**difference(risk[:,NOM],opponent)))
        for j in (names.index(k+".raw")for k in g.MECHANISMS):
            delta=100.*(risk[:,j]-risk[:,RAW])
            self.ablation.append((dict(**meta,control=names[j]),delta))


    def external(self,tag,v,groups,porous,draws=DRAWS):
        assert v.shape==(g.NS,g.LOOK,len(EXTERNAL))
        primary={}
        for panel,s in R.CUT.items():
            a=v[:,s]
            unit=groups[s]
            meta=dict(**tag,task="field",panel=panel)
            err=distribution(a,panel,unit,draws)
            risk=g.ratio(err,err[:,HOLD:HOLD+1])
            self.compare(meta,risk,EXTERNAL)
            if panel in R.MAIN:
                primary[panel]=risk
            hit,tie=proportions(a)
            pooled=(a*a).mean((0,1))
            for j,name in enumerate(EXTERNAL):
                self.field.append(dict(**meta,reader=name,n=len(unit),units=len(np.unique(unit)),
                    rmse=err[0,j],hold=err[0,HOLD],skill=100*(1.-risk[0,j]),
                    pooled=g.points(pooled[j],pooled[HOLD]),hit=hit[j],ties=tie[j],
                    kelvin=50.*err[0,j]if panel=="Collision"else ""))
            for field,labels in subsets(panel,porous,unit).items():
                for label in np.unique(labels):
                    selected=labels==label
                    w=a[:,selected]
                    self.describe(meta,field,label,w)
                    if panel=="Porous":
                        self.describe(meta,"without_"+field,label,a[:,~selected])
        rows=[primary[k]for k in R.MAIN]
        combined=sum(w*v for w,v in zip(R.WT,rows))
        self.compare(dict(**tag,task="field",panel="Macro"),combined,EXTERNAL,rows)

    def describe(self,meta,field,label,w):
        z=w.mean((0,1))
        b=z[HOLD]
        # Pre-specified breakdown of descriptive panels. Retain the
        # entire reader matrix separately for the same fixed strata.
        for j,name in enumerate(EXTERNAL):
            self.bygroup.append(dict(**meta,group=field,level=label,cases=w.shape[1],
                                    reader=name,rmse=z[j],hold=b,skill=g.points(z[j],b)))
        rival=envelope_map(EXTERNAL)
        for key in ("sameBudget","sameAll","current","historical","broad"):
            cols=rival[key]
            j=cols[z[cols].argmin()]
            self.details.append(dict(**meta,group=field,level=label,cases=w.shape[1],
                envelope=key,reader=EXTERNAL[j],rmse=z[NOM],hold=b,other=z[j],
                skill=g.points(z[NOM],b),delta=100*g.ratio(z[j]-z[NOM],b),
                reduction=g.points(z[NOM],z[j])))

    def interventions(self,tag,v,parts,draws=DRAWS):
        assert v.shape==(g.NS,3,g.G,3,len(INTERNAL))
        assert parts.shape==(g.NS,25,3,len(INTERNAL))
        for i,panel in enumerate(g.FAMILY):
            for h in range(3):
                meta=dict(**tag,task="signed%d"%(h+1),panel=panel)
                a=v[:,i,:,h]
                values=distribution(a,panel,np.arange(g.G),draws)
                risk=g.ratio(values,values[:,HOLD:HOLD+1])
                self.compare(meta,risk,INTERNAL)
        for j,(i,level,age,sel)in enumerate(g.signed_bins()):
            for h in range(3):
                val=parts[:,j,h,:].mean(0)
                for a,name in enumerate(INTERNAL):
                    self.internal.append(dict(**tag,task="signed%d"%(h+1),
                        panel=g.FAMILY[i],resolution=level,age=age,reader=name,
                        files=int(sel.any(1).sum()),quartets=int(sel.sum()),
                        sse=val[a],energy=val[HOLD],skill=g.points(val[a],val[HOLD])))

    def simultaneous(self):
        # One max-absolute standardized deviation across all registered
        # raw ablations, three primary panels, both clocks, all policies.
        # Use a separate family for the primary signed effects.
        critical={}
        for task in ("field","signed1"):
            def selected(m):
                group=R.MAIN if task=="field"else g.FAMILY
                return m["task"]==task and m["panel"]in group
            series=[z for m,z in self.ablation if selected(m)]
            adj=simultaneous(series)
            critical.update({id(z):t for z,t in zip(series,adj)})
        for m,z in self.ablation:
            a,b=interval(z)
            simultaneous_low,simultaneous_high,n,c=critical.get(id(z),(np.nan,np.nan,0,np.nan))
            self.family.append(dict(**m,delta=z[0],lo=a,hi=b,
                minReplicate=z[1:START].min(),wins=int((z[1:START]>0).sum()),
                family=n,critical=c,simLo=simultaneous_low,simHi=simultaneous_high))

    def save(self,path):
        self.simultaneous()
        tables=dict(fields=self.field,interventions=self.internal,strata=self.bygroup,
                    stresses=self.details,paired=self.pairs,ablation=self.family,
                    envelopes=self.envelope,replicates=self.seeds,selection=self.winners)
        for key,values in tables.items():
            g.table(path/(key+".csv"),values)


def simultaneous(v):
    if not v:
        return []
    z=np.stack(v)
    assert z.shape[1]>START
    delta=z[:,START:]-z[:,0:1]
    scale=delta.std(1,ddof=1)
    good=(scale>0)&np.isfinite(delta).all(1)
    q=np.abs(delta[good])/scale[good,None]
    c=np.percentile(q.max(0),95)if q.size else 0.
    return [(x-c*s,x+c*s,len(v),c)for x,s in zip(z[:,0],scale)]


def subsets(panel,porous,unit):
    if panel=="Porous":
        u,classes=porous
        return {"Ra":u[:,0],"length":u[:,1],"permeability":classes}
    if panel=="FilterDNS":
        assert len(unit)==536
        return {"block67":np.arange(536)//67}
    if panel=="Collision":
        assert (unit.reshape(-1,3)==unit[::3,None]).all()
        return {"window":np.arange(len(unit))%3}
    return {}


def compare_all(study,draws=DRAWS,parts=R.BUDGETS):
    import time
    start=time.monotonic()
    c=Comparisons()
    for budget in parts:
        for k,p in enumerate(g.POLICY):
            tag=dict(budget=budget,policy=p)
            c.external(tag,study.joint(budget,k,"external"),study.units,study.porous,draws)
            c.interventions(tag,study.joint(budget,k,"signed"),
                            study.joint(budget,k,"stratified"),draws)
            print("resampled",draws,budget,p,round(time.monotonic()-start,2),flush=True)
    c.save(study.report)
    return c
