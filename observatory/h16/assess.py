"""Assess signed recovery, action regret and reliability offline."""
import numpy as np
from . import blind_protocol as B,outcomes as O,tournament as T
from observatory.h15 import mechanism as M,laws,resample as R,recovery

def action_loss(y,values,policy):
    r=np.stack([T.rmse(values[n]["raw"],y)for n in B.PLANS],axis=2)
    act=policy["action"]
    ix=np.broadcast_to(np.arange(len(act))[:,None],act.shape)
    i=np.broadcast_to(np.arange(act.shape[1])[None],act.shape)
    selected=r[ix,i,act]
    oracle=r.min(2)
    coin=r.mean(2)
    truth=r[:,:,0]-r[:,:,1]
    estimate=policy["value"][:,:,1]-policy["value"][:,:,0]
    policy_fixed=policy["design"].argmax(1)
    source=r[ix,i,policy_fixed[:,None]]
    baseline=r.mean((0,1))
    error=selected.mean()
    return dict(first=float(baseline[0]),second=float(baseline[1]),risk=float(error),
             per_seed_fixed_first=r[:,:,0].mean(1).tolist(),per_seed_fixed_second=r[:,:,1].mean(1).tolist(),
             per_seed_policy=selected.mean(1).tolist(),oracle=float(oracle.mean()),coin=float(coin.mean()),
             thermal_plan=float(act.mean()),vs_coin=float(R.ratio(error,coin.mean())),
             vs_static=float(R.ratio(error,baseline.min())),vs_design=float(R.ratio(error,source.mean())),
             ideal_vs_static=float(R.ratio(oracle.mean(),baseline.min())),
             cheated_advantage=float(R.ratio(oracle.mean(),error)),
             value_corr=correl(truth,estimate),match=float(np.mean(act==r.argmin(2))),
             regret=float(error-oracle.mean()))

def correl(x,y):
    v=x.ravel()-x.mean()
    z=y.ravel()-y.mean()
    return float((v*z).sum()/max(1.e-24,np.sqrt((z*z).sum()*(v*v).sum())))

def value_scores(y,data):
    p=data["raw"]
    quality=M.classify(p,data["prob"],y,data["rate"])
    q=laws.dct().double().numpy()
    z=p@q
    v=y@q
    benefit=2*z*v-z*z
    loss=((z-v)**2).sum(2,keepdims=True)
    margin=(loss+benefit).clip(min=0)**.5-loss**.5
    by_loss=data["margin"]
    result=dict(brier=quality["brier"],source_constant=quality["source_constant"],
                brier_baseline=.25,brier_oracle=quality["oracle_constant"],auc=quality["auc"],
                ece=quality["ece"],pred=quality["predicted"],real=quality["positive"],
                brier_gain=.25-quality["brier"],bins=quality["bins"],
                score_corr=correl(by_loss,margin),AUCmargin=M.auc(by_loss,benefit>0.),
                AUCmean=M.auc(data["gain"],benefit>0.))
    raw=T.rmse(p,y).mean()
    for tag in T.DECISIONS:
        risk=float(T.rmse(data[tag],y).mean())
        result[tag+"_gain"]=float(R.ratio(risk,raw))
        result[tag+"_vs_hold"]=float(R.ratio(risk,T.rmse(0.,y).mean()))
    for k,keep in (("positive",data["prob"]>=.5),("rmse",by_loss>=0.),("mean",data["gain"]>=0.)):
        result[k+"_coverage"]=float(keep.mean())
        result[k+"_precision"]=float((benefit[keep]>0).mean()) if np.any(keep)else None
        result[k+"_relative_energy"]=float((benefit*keep).sum()/(len(z)*np.sum(y*y)+1.e-20))
    # The best per-case subset using true labels is diagnostic only.
    best=np.where(benefit>0,z,0)
    result["oracle"]=float(R.ratio(T.rmse(best,v).mean(),raw))
    return result

def controls(join,raw,exposure):
    # Conditional on the *training archive's* distribution of delivery clocks,
    # the threshold 1.0 is nominal. Compare errors within quartiles, with
    # no privileged clock values supplied at prediction time.
    ix=join["subsets"]["Thermal"]
    pred=raw[:,ix]
    y=join["response"][ix]
    t=join["time"]
    err=T.rmse(pred,y)
    hold=T.rmse(0.,y)
    groups=dict(clock_skew=np.abs(t[:,2]-t[:,1]-1.),
                time_at_cutoff=t[:,0],amplitude=join["amplitude"])
    rows=[]
    for key,g in groups.items():
        for k,a in enumerate(np.array_split(np.argsort(g,kind="stable"),4)):
            rows.append(dict(feature=key,quartile=k+1,n=len(a),low=float(g[a].min()),
                high=float(g[a].max()),rmse=float(err[:,a].mean()),hold=float(hold[a].mean()),
                vs_hold=float(R.ratio(err[:,a].mean(),hold[a].mean())),
                thermal_action=float(exposure[:,ix][:,a].mean())))
    return rows

def pool(join,mode):
    primary=join["proof"]["primary"]
    policy=O.policy(join,mode)
    y=join["response"]
    table={}
    methods={}
    details={}
    def append(arm,views):
        data=O.choose(views,policy["action"])
        pred=data["raw"]
        table[arm]=T.rmse(pred,y)
        for k in B.PLANS:table[k+"/"+arm]=T.rmse(views[k]["raw"],y)
        if arm in B.ARMS[mode]:
            for tag in ("early",*T.DECISIONS):table[tag+"/"+arm]=T.rmse(data[tag],y)
        for panel in T.panels(mode):
            ix=join["subsets"][panel]
            focus=y[ix]
            d={k:v[:,ix]for k,v in data.items()}
            scores=M.signed_metrics(d["raw"],focus)
            if arm in B.ARMS[mode]:
                costs=value_scores(focus,d)
                prob=d["prob"]
            else:costs=None;prob=None
            methods.setdefault(panel,{})[arm]=dict(signal=scores,value=costs)
            if arm==primary:
                act={k:v[:,ix]if k!="design"else v for k,v in policy.items()}
                tests={k:dict(raw=v["raw"][:,ix])for k,v in views.items()}
                extra={}
                for k in B.PLANS:
                    extra[k]=recovery.empirical(join["inputs"][k][ix],focus,
                        join["block"][ix],join["units"][ix],views[k]["prob"][:,ix])
                details[panel]=dict(action=action_loss(focus,tests,act),neighbors=extra)
                if panel=="Thermal":details[panel]["sensitivity"]=controls(join,pred,policy["action"])
    for arm in B.ARMS[mode]:
        append(arm,O.pull(join,mode,arm))
    for arm,views in O.classic(join,mode):append(arm,views)
    return table,dict(methods=methods,details=details)
