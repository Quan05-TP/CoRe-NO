"""Paired re-selection tests of fixed, predeclared actions.

Every draw keeps windows together. The same draw applies to seeds for all
readouts, policy interventions, numerical alternatives and panels.
"""
from pathlib import Path
import numpy as np
import sys,csv
from . import score_main as Q
D,QZ,QH,QT = Q.D,Q.Z,Q.H,Q.T
LAYOUTS = Q.POLICIES
K = ("RMSE","Brier","SectorBrier")
PANELS = (*Q.PANELS,"Macro")
MASTER = 65017351
BUDGET = ("All","Library","Traditional","Numerical","Single","Incumbent","Trace")


def options(metric):
    if metric==0:
        names = list(D.METHODS)
        methods = [[s for s in names if s!="End"],
               [s for s in names if s not in D.PRIORS and s!="End"],
               list(D.PRIORS),
               ["Simple","Single","Search","Inverse","Recovery","Weighted","Winner",
                "Strong","Regrid","Stack","Anchor","Center",*D.CLOCKS,*D.PACED],
               [s for s in names if s!="End"],["Center"],["Trace"]]
        return names,QT,{k:[names.index(z)for z in v]for k,v in zip(BUDGET,methods)}
    names = list(D.TESTS)
    alt = [i for i in range(len(names))if i!=Q.PRIMARY]
    return names,Q.PRIMARY,dict(All=alt,Static=[names.index("Static")],
                   Rate=[names.index("Rate")],Relation=[names.index("Relation")],
                   Single=alt,Self=[i for i,name in enumerate(names)if name.startswith("Self")],
                   Opposite=[i for i,name in enumerate(names)if name.startswith("Other")])


def load(out):
    with np.load(out/"blocks.npz",allow_pickle=False)as z:
        a,b = z["main"],z["evidence"]
    if (a.shape!=(4,3,8,sum(Q.COUNT),len(D.METHODS))or
            b.shape!=(4,2,8,sum(Q.COUNT),len(D.TESTS)) or
            not all(np.isfinite(h).all() for h in (a,b))):
        raise ValueError("incomplete scores")
    return a,b


def normalize(v,metric):
    # Use the same panel normalizer in every seed draw as in the
    # observed decision. No offset is added, even on tiny errors.
    if metric:
        return v
    den = v[...,QZ:QZ+1]
    if np.any(den<=0):
        raise ValueError("zero population power")
    return v/den


def cells():
    start = 0
    for n in Q.COUNT:
        yield slice(start,start+n)
        start += n


def paired_samples(n,metric,data,seed=MASTER,chunk=96):
    # data shape [8,1411,readers]. Draws are regenerated deterministically
    # for every layout and metric for valid cross-policy contrasts.
    rng = np.random.default_rng(seed)
    a = [np.ascontiguousarray(data[:,s].transpose(1,0,2)).reshape(k,-1)
         for s,k in zip(cells(),Q.COUNT)]
    for i in range(0,n,chunk):
        b = min(chunk,n-i)
        w = rng.multinomial(8,np.full(8,.125),size=b)/8.
        result = []
        for z,h in zip(a,Q.COUNT):
            weights = rng.multinomial(h,np.full(h,1./h),size=b)/h
            y = (weights@z).reshape(b,8,-1)
            result.append(normalize((w[:,None]@y)[:,0],metric))
        yield np.stack(result,1)


def scores(v,who,budget):
    # v [draw,panel,method]. The strongest rival is reselected for
    # each panel and every draw. Its macro need not be a single model.
    base = v[:,:,who]
    agg = np.einsum("k,bkm->bm",Q.MASS,v)
    nom = np.column_stack([base,agg[:,who]])
    scores = {}
    for label,indices in budget.items():
        cand = v[:,:,indices]
        low = cand.min(2)
        portable = agg[:,indices].min(1)
        macro = portable if label=="Single" else low@Q.MASS
        scores[label] = np.column_stack([low,macro])
    return nom,scores


def evaluate(data,metric,policy,n=10000):
    names,who,budget = options(metric)
    means = np.stack([data[:,sl].mean(1) for sl in cells()],axis=1)
    exact = normalize(means.mean(0,keepdims=True),metric)
    observed,other = scores(exact,who,budget)
    base = observed[0]
    trial,paired = scores(normalize(means,metric),who,budget)
    samples = []
    comparison = {k:[]for k in budget}
    for draw in paired_samples(n,metric,data):
        a,b = scores(draw,who,budget)
        samples.append(a)
        for k in budget:
            comparison[k].append(b[k])
    records = []
    nom = np.concatenate(samples)
    ci = np.percentile(nom,[2.5,97.5],0)
    scale = 1. if metric else 100.
    for label,ix in budget.items():
        alternative = other[label][0]
        values = np.concatenate(comparison[label])
        best = exact[0][:,ix].argmin(1)
        global_ = int(np.argmin(Q.MASS@exact[0][:,ix]))
        # Require an actual positive competitor risk for relative reporting.
        delta = scale*(values-nom)
        gap = scale*(alternative-base)
        advantage = np.percentile(delta,[2.5,97.5],axis=0)
        wins = np.sum(paired[label]>trial,axis=0)
        for j,tag in enumerate(PANELS):
            if j==len(Q.PANELS):
                name = names[ix[global_]]if label=="Single"or len(ix)==1 else "per-panel"
            else:
                name = names[ix[best[j]]]
            den = alternative[j]
            records.append(dict(layout=policy,metric=K[metric],panel=tag,against=label,
                  method=names[who],rival=name,risk=base[j],baseline=alternative[j],
                  riskLow=ci[0,j],riskHigh=ci[1,j],gap=gap[j],
                  relative=100.*(1.-base[j]/den)if den>0 else np.nan,
                  lo=advantage[0,j],hi=advantage[1,j],wins=int(wins[j]),
                  passAll=int(wins[j]==8 and advantage[0,j]>0)))
    return records,base,nom


def summaries(a,b):
    table = []
    unit = []
    for p,layout in enumerate(LAYOUTS):
        for metric in range(3):
            v = a[p,0]if metric==0 else b[p,metric-1]
            raw = np.stack([v[:,s].mean(1)for s in cells()],axis=1)
            m = normalize(raw,metric)
            means = normalize(raw.mean(0),metric)
            names = options(metric)[0]
            def extra(x):
                return np.concatenate([x,(Q.MASS@x)[...,None,:]],-2)
            per = extra(m)
            risk = extra(means)
            if not metric:
                mse = np.stack([a[p,1,:,s].mean((0,1))for s in cells()])
                freq = np.stack([a[p,2,:,s].mean((0,1))for s in cells()])
                ms = extra(normalize(mse,0))
                hits = extra(freq)
            for j,panel in enumerate(PANELS):
                for h,name in enumerate(names):
                    val = risk[j,h]
                    info = dict(layout=layout,metric=K[metric],panel=panel,method=name)
                    table.append(dict(**info,risk=val,skill=100.*(1.-val)if metric==0 else "",
                        absolute=raw[:,j,h].mean()if j<len(Q.PANELS) else "",
                        mseSkill=100.*(1.-ms[j,h])if not metric else "",
                        winRate=hits[j,h]if not metric else "",
                        rank=1+int((risk[j]<val).sum()),
                        ties=int((risk[j]==val).sum()),seedSD=per[:,j,h].std(ddof=1)))
                    for t,tag in enumerate(per[:,j,h]):
                        unit.append(dict(**info,seed=t,risk=tag))
    return table,unit


def report(out,n=10000):
    a,b = load(out)
    table,unit = summaries(a,b)
    Q.table(out/"risk.csv",table)
    Q.table(out/"seeds.csv",unit)
    evidence = []
    alt = []
    for metric in range(3):
        scenarios = []
        for p,layout in enumerate(LAYOUTS):
            v = a[p,0] if metric==0 else b[p,metric-1]
            tests,exact,draws = evaluate(v,metric,layout,n)
            evidence.extend(tests)
            scenarios.append((exact,draws))
            print(K[metric],layout,*[round(float(j),7)for j in exact],flush=True)
        val,sample = scenarios[0]
        factor = 100. if metric==0 else 1.
        for j,(v,z) in enumerate(scenarios[1:],1):
            delta = factor*(z-sample)
            l,h = np.percentile(delta,[2.5,97.5],axis=0)
            for i,panel in enumerate(PANELS):
                alt.append(dict(metric=K[metric],panel=panel,against=LAYOUTS[j],
                       gain=factor*(v[i]-val[i]),lo=l[i],hi=h[i]))
    Q.table(out/"test.csv",evidence)
    Q.table(out/"policy.csv",alt)
    print(len(table),len(unit),len(evidence),len(alt),flush=True)


if __name__=="__main__":
    report(Path(sys.argv[1]))
