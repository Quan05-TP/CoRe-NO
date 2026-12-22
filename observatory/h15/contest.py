"""Paired rankings on all trajectories, including failed decisions."""
import numpy as np
from . import protocol as P,panels_score as ps,resample as rs

def rmse(p,y):
    return np.sqrt(np.mean((p-y)**2,-1))

def gains(y,p):
    return rs.ratio(rmse(p,y).mean(),rmse(0,y).mean())

def risk_table(y,rows,action,mode):
    scores={}
    neural=P.NEURAL if mode=="both" else P.STRICT
    for arm in (*neural,*P.CLOSED):
        scores[arm]=rmse(ps.choose(rows,action,arm),y)
        for name in P.PLANS:scores[name+"/"+arm]=rmse(rows[name][arm]["raw"],y)
    for arm in neural:
        for field in ("early","corrected"):
            scores[field+"/"+arm]=rmse(ps.choose(rows,action,arm,field),y)
        scores["select/"+arm]=rmse(ps.channelwise(rows,action,arm),y)
    return scores

def library(mode):
    neural=P.NEURAL if mode=="both" else P.STRICT
    raw=neural+P.CLOSED
    single=[j for j in raw if j!=P.PRIMARY]
    other=[j for j in neural if j!=P.PRIMARY]
    cap=[*P.CLOSED,*[j for j in neural if j in P.STANDARD]]
    fixed=[n+"/"+arm for n in P.PLANS for arm in single]
    augmented=[p+"/"+j for p in ("select","corrected")for j in other]
    rows={"all":(P.PRIMARY,single),
          "neural":(P.PRIMARY,other),
          "standard":(P.PRIMARY,cap),
          "full_budget":(P.PRIMARY,[*single,*fixed]),
          "with_calibration":(P.PRIMARY,[*single,*augmented]),
          "same_updates":("early/"+P.PRIMARY,["early/"+j for j in other]),
          "early_vs_raw":("early/"+P.PRIMARY,[P.PRIMARY]),
          "calibrated":("corrected/"+P.PRIMARY,[*single,*augmented]),
          "selected":("select/"+P.PRIMARY,[*single,*augmented]),
          "decision":("select/"+P.PRIMARY,[P.PRIMARY]),
          "static":(P.PRIMARY,[n+"/"+P.PRIMARY for n in P.PLANS])}
    for n in P.PLANS:
        rows["within_"+n]=(n+"/"+P.PRIMARY,[n+"/"+j for j in single])
        rows["value_"+n]=(P.PRIMARY,[n+"/"+P.PRIMARY])
    for j in single:rows["versus_"+j]=(P.PRIMARY,[j])
    return rows

def score_one(t,ids,join,kind,mode,reps):
    labels=join["block"][ids]
    starts=join["initial"][ids]
    panel={n:v[:,ids]for n,v in t.items()}
    races,draws=rs.tournament(panel,library(mode),kind,labels,starts,reps)
    by_seed={n:v.mean(1)for n,v in panel.items()}
    avg={n:v.mean()for n,v in by_seed.items()}
    ordered=sorted(avg,key=avg.get)
    raw=set(library(mode)["all"][1])|{P.PRIMARY}
    def entry(n):
        return dict(name=n,mean=float(avg[n]),seeds=by_seed[n].tolist(),
            sd=float(by_seed[n].std(ddof=1)),vs_hold=float(rs.ratio(avg[n],avg["Hold"])),
            paired_gain=float(rs.ratio(avg[P.PRIMARY],avg[n])),
            seed_wins=int((by_seed[P.PRIMARY]<by_seed[n]).sum()))
    ranking=[entry(n)for n in ordered if n in raw]
    by_group=[]
    for b in np.unique(labels):
        sub={n:float(panel[n][:,labels==b].mean())for n in sorted(raw)}
        best=min((n for n in sorted(raw)if n!=P.PRIMARY),key=sub.get)
        by_group.append(dict(block=str(b),n=int((labels==b).sum()),primary=sub[P.PRIMARY],
             vs_hold=float(rs.ratio(sub[P.PRIMARY],sub["Hold"])),best=best,rival=sub[best],
             gain=float(rs.ratio(sub[P.PRIMARY],sub[best])),risks=sub))
    return dict(n=len(ids),starts=len(np.unique(starts)),blocks=by_group,ranking=ranking,
                 full=[entry(n)for n in ordered],comparisons=races),draws

def subsets(mode):
    if mode=="flow":return ("Pressure","Maze","Inclusions","Discontinuous")
    if mode=="wave":return ("Thermal","Official","AllThermal")
    return ("Pressure","Thermal","Inclusions","Discontinuous","Official","AllThermal","Maze")

def short(join,reps=rs.REPS):
    stats={}
    cross={}
    for mode in ("both","flow","wave"):
        out,prior=ps.readers(join,mode)
        a=ps.policies(join,mode)["action"]
        table=risk_table(join["response"],out,a,mode)
        del out
        for panel in subsets(mode):
            b="thermal"if panel in ("Thermal","Official","AllThermal")else "pressure"
            report,draws=score_one(table,join["subsets"][panel],join,b,mode,reps)
            stats[mode+"/"+panel]=report
            if panel in ("Pressure","Thermal"):
                cross[mode,panel]=report["comparisons"],draws
            print(mode,panel,report["ranking"][0]["name"],round(report["comparisons"]["all"]["gain"],4),flush=True)
    macro={"both":rs.combine([cross["both",p]for p in ("Pressure","Thermal")]),
           "excluded":rs.combine([cross["flow","Pressure"],cross["wave","Thermal"]])}
    return dict(details=stats,macro=macro,draws=reps)
