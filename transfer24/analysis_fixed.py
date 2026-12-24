"""Additional simultaneous contrasts after opening the H24 tables.

Do not replace the registered winner selection or claim confirmatory
inference from this exploratory family. Uses only published block risks.
"""
from pathlib import Path
import sys
import numpy as np
from . import analysis_risk as R
Q = R.Q


def study(out,draws=10000):
    a,b = R.load(out)
    methods = list(R.D.METHODS)
    timed = {r[2]:r[0] for r in R.D.J.PAIR}
    pairs = [(timed[z[5:]],z) for z in R.D.PACED]
    records = []
    for metric,g in enumerate((a[0,0],b[0,0],b[0,1])):
        ids,i,indices = R.options(metric)
        matrix = []
        for j in indices["All"]:
            matrix.extend((panel,k,i,j,"Main") for k,panel in enumerate(R.PANELS))
        if metric==0:
            for h,t in pairs:
                matrix.append(("Dedalus",4,ids.index(h),ids.index(t),"Budget"))
                if h!=timed["Independent"]:
                    for u,v in ((h,timed["Independent"]),(t,"FixedIndependent")):
                        matrix.append(("Dedalus",4,ids.index(u),ids.index(v),"Structure"))
        e = np.array([r[1:4]for r in matrix],int)
        def contrast(p):
            agg = np.einsum("k,bkm->bm",Q.MASS,p)
            allp = np.concatenate([p,agg[:,None]],axis=1)
            return (100. if not metric else 1.)*(
                allp[:,e[:,0],e[:,2]]-allp[:,e[:,0],e[:,1]])
        val = np.stack([g[:,sl].mean(1) for sl in R.cells()],axis=1)
        est = contrast(R.normalize(val.mean(0,keepdims=True),metric))[0]
        replicas = contrast(R.normalize(val,metric))
        diff = np.vstack([contrast(v) for v in R.paired_samples(draws,metric,g)])
        se = diff.std(0,ddof=1)
        ok = se>1.e-13
        piv = np.abs(diff[:,ok]-est[ok])/se[ok]
        crit = np.percentile(piv.max(1),95.)
        point = np.percentile(diff,[2.5,97.5],axis=0)
        for j,(panel,k,h,t,kind) in enumerate(matrix):
            records.append(dict(metric=R.K[metric],panel=panel,kind=kind,model=ids[h],
                    control=ids[t],gain=est[j],lo=point[0,j],hi=point[1,j],
                    wins=int((replicas[:,j]>0).sum()),se=se[j],
                    crit=crit,sim_lo=est[j]-crit*se[j],sim_hi=est[j]+crit*se[j]))
    Q.table(out/"fixed.csv",records)
    print(len(records))


if __name__=="__main__":
    study(Path(sys.argv[1]))
