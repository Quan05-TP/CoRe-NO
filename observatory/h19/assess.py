"""Frozen-forecast tests of sensing, modal utility and full-field dynamics."""
import numpy as np
from ..h18 import causal,risk as credit
from . import matrix as B,outcomes as O,tournament as T
from ..h15 import mechanism as M,laws,resample as R,recovery
from ..h16.assess import action_loss as previous_action_loss,correl
from ..h16.cases import PLANS as H16_PLANS

# Match the mathematical DCT in float64. A float32 cast before applying
# the identity would leave a nonzero residual for near-zero gains.
i=np.arange(4,dtype="f8")
C=np.cos((i[:,None]+.5)*i[None,:]*np.pi/4.)/np.sqrt(2.)
C[:,0]/=np.sqrt(2.)
U=np.kron(C,C)
np.testing.assert_allclose(U,laws.dct().double().numpy(),atol=2.e-8)
A=credit.designs().double().numpy()
H=credit.allocation()[1].numpy().astype(bool)
def add_decisions(d):
    if "allocation"in d or "amplitude"in d:raise ValueError("already decoded")
    a=d["raw"]@U
    d["allocation"]=d.pop("credit")
    d["amplitude"]=d.pop("soft")
    for name,weight in (("positive",d["prob"]>=.5),("credit",d["allocation"]>=0.),
                        ("soft",d["amplitude"]),("joint",d["decision"])):
        d[name]=(a*weight)@U.T
    return d

def utility(d,y):
    """Assess all policies in physical units including signals that were refused."""
    p=d["raw"]
    raw=T.rmse(p,y)
    hold=T.rmse(0.,y)
    best=d["utility"].argmax(-1)
    a=p@U
    b=y@U
    q=2*a*b-a*a
    shares=q/np.maximum(1.e-30,16.*(hold+raw))[...,None]
    # All utility and credit predictions have been returned to physical units.
    real=hold[:,None]-T.rmse(a[:,:,None]*A,b[:,None,:])
    np.testing.assert_allclose(shares.sum(-1),real[...,15],rtol=1.e-5,atol=1.e-9)
    if not np.array_equal(A[best],d["decision"]):raise ValueError("decision")
    actual=np.take_along_axis(real,best[...,None],axis=-1)[...,0]
    ideal=real.max(-1)
    score=d["utility"].max(-1)
    modal=M.classify(p,d["prob"],y,d["rate"])
    z=dict(brier=modal["brier"],source_constant=modal["source_constant"],
           brier_oracle=modal["oracle_constant"],auc=modal["auc"],ece=modal["ece"],
           pred=modal["predicted"],real=modal["positive"],bins=modal["bins"],thresholds=modal["thresholds"],
           coverage_70=modal["cautious"]["coverage"],precision_70=modal["cautious"]["observed"],
           cost_70=modal["cautious"]["risk"],credit_corr=correl(d["allocation"],shares),
           credit_auc=M.auc(d["allocation"],q>0.),credit_bias=float((d["allocation"]-shares).mean()),
           utility_rmse=float(np.sqrt(np.mean((real-d["utility"])**2))),
           utility_corr=correl(d["utility"],real),
           preference_corr=correl(d["utility"]-d["utility"].mean(2,keepdims=True),
                                  real-real.mean(2,keepdims=True)),
           correct=float((best==real.argmax(-1)).mean()),oracle_gain=float(ideal.mean()),
           regret=float((ideal-actual).mean()),chosen_corr=correl(score,actual),
           predicted_gain=float(score.mean()),actual_gain=float(actual.mean()),
           chosen_drop=float((best==0).mean()),chosen_keep=float((best==15).mean()),
           chosen_reverse=float((best==20).mean()),other_scale=float((best>=16).mean()),
           false_gain=float(((actual<0)&(score>0)).mean()),
           false_cost=float(np.maximum(-actual,0.).mean()),
           oracle_positive=float(R.ratio(T.rmse(np.where(q>0,a,0.),b).mean(),raw.mean())))
    for name in T.DECISIONS:
        err=T.rmse(d[name],y)
        z[name+"_gain"]=float(R.ratio(err.mean(),raw.mean()))
        z[name+"_vs_hold"]=float(R.ratio(err.mean(),hold.mean()))
    for name,keep in (("positive",d["prob"]>=.5),("credit",d["allocation"]>=0.),("joint",d["decision"]!=0.)):
        z[name+"_coverage"]=float(keep.mean())
        z[name+"_precision"]=float((q[keep]>0).mean())if keep.any()else None
    z["bands"]=[]
    for k,h in enumerate(H):
        real_k=shares[...,h].sum(2)
        estimate=d["allocation"][...,h].sum(2)
        z["bands"].append(dict(index=k,contribution=float(real_k.mean()),
           predicted=float(estimate.mean()),correlation=correl(estimate,real_k),
           positive=float((real_k>0.).mean()),kept=float((d["decision"][...,h]!=0.).mean())))
    return z


def branches(data,y,p):
    q=data["paths"]
    w=data["weights"]
    r=T.rmse(q,y[:,None])
    err=T.rmse(p,y)
    uniform=T.rmse(q.mean(2),y)
    j=np.take_along_axis(r,w.argmax(2)[...,None],axis=2)[...,0]
    score=(w*r).sum(2)
    return dict(interventions=r.mean((0,1)).tolist(),weights=w.mean((0,1)).tolist(),
                weighted_risk=float(score.mean()),hard_risk=float(j.mean()),
                mixture=float(err.mean()),forced_equal=float(uniform.mean()),
                gain_vs_equal=float(R.ratio(err.mean(),uniform.mean())),
                oracle=float(r.min(2).mean()),match=float((w.argmax(2)==r.argmin(2)).mean()),
                disagreement=float(np.sqrt(q.var(2).mean(-1)).mean()),
                spread_vs_error=correl(np.sqrt(q.var(2).mean(-1)),err),
                max_probability=float(w.max(2).mean()))

def action_loss(y,tests,policy):
    # The two-action score from H16 takes a name-indexed dictionary.
    # Map its legacy long key onto the real 12-frame measurements.
    if set(tests)!=set(B.PLANS):raise ValueError("layout mismatch")
    return previous_action_loss(y,{old:tests[new]for old,new in zip(H16_PLANS,B.PLANS)},policy)


def action(y,tests,policy):
    legacy=policy["legacy"].argmax(2)
    rep=action_loss(y,tests,policy)
    old=action_loss(y,tests,dict(policy,action=legacy,value=policy["legacy"]))
    rep.update(legacy=old["risk"],legacy_corr=old["value_corr"],
               vs_legacy=float(R.ratio(rep["risk"],old["risk"])),
               switched=float((legacy!=policy["action"]).mean()))
    proxy={k:dict(raw=policy["proxy"][:,:,j])for j,k in enumerate(B.PLANS)}
    diag=action_loss(y,proxy,policy)
    rep.update(proxy_corr=diag["value_corr"],proxy_match=diag["match"],proxy_cost=diag["risk"])
    return rep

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
        table["legacy/"+arm]=T.rmse(O.choose(views,policy["legacy"].argmax(2))["raw"],y)
        for k in B.PLANS:table[k+"/"+arm]=T.rmse(views[k]["raw"],y)
        neural=arm in B.ARMS[mode]
        if neural:
            add_decisions(data)
            for tag in ("early",*T.DECISIONS):table[tag+"/"+arm]=T.rmse(data[tag],y)
        for panel in T.panels(mode):
            ix=join["subsets"][panel]
            focus=y[ix]
            d={k:v[:,ix]for k,v in data.items()}
            scores=M.signed_metrics(d["raw"],focus)
            costs=utility(d,focus)if neural else None
            methods.setdefault(panel,{})[arm]=dict(signal=scores,value=costs)
            if arm==primary:
                act={k:v[:,ix]if k!="design"else v for k,v in policy.items()}
                tests={k:dict(raw=v["raw"][:,ix])for k,v in views.items()}
                extra={}
                for k in B.PLANS:
                    extra[k]=recovery.empirical(join["inputs"][k][ix],focus,
                        join["block"][ix],join["units"][ix],views[k]["prob"][:,ix])
                details[panel]=dict(action=action(focus,tests,act),neighbors=extra)
    for arm in B.ARMS[mode]:
        append(arm,O.pull(join,mode,arm))
    for arm,views in O.classic(join,mode):append(arm,views)
    return table,dict(methods=methods,details=details)

def shell():
    a,b=np.indices((10,10))
    return np.minimum.reduce((a+1,b+1,10-a,10-b))

TIMES=(-3.5,-1.5,-.5,.5,1.5)

def aligned(p,y):
    # Time x [−.5,+.5] remains fixed, compare to y shifted ±1 frame.
    x=p[:,:,2:4]
    def dot(i):
        v=y[:,2+i:4+i]
        return np.array([M.coherent(q,v)for q in x])
    here=dot(0)
    prev=dot(-1)
    after=dot(1)
    return dict(aligned=float(here.mean()),previous=float(prev.mean()),later=float(after.mean()),
                previous_diff=float((prev-here).mean()),later_diff=float((after-here).mean()),
                previous_wins=int((prev>here).sum()),later_wins=int((after>here).sum()))

def changes(a,ix,p,y):
    """Frozen interventions expose the difference between fitting and predicting."""
    m=shell()
    areas={"deep":m>=4,"near":m==1,"all":m>=1}
    output={}
    for label in sorted(set(a)-{"hidden","fit","weights","paths","support"}):
        if label not in a:continue
        alt=a[label][:,ix].reshape(p.shape)
        sample={}
        for name,mask in areas.items():
            truth=y[:,-1,mask]
            r0=T.rmse(alt[:,:,-1,mask],truth)
            r=T.rmse(p[:,:,-1,mask],truth)
            sample[name]=dict(intervened=float(r0.mean()),full=float(r.mean()),
                gain=float(R.ratio(r.mean(),r0.mean())),positive_seeds=int((r.mean(1)<r0.mean(1)).sum()),
                positive_rate=float((r<r0).mean()))
            if "fit"in a:
                before,after,g=np.moveaxis(a["fit"][:,ix],2,0)
                sample[name].update(pre=float(before.mean()),post=float(after.mean()),
                    feedback=float(g.mean()),violations=int((after>before*1.0002+1.e-6).sum()),
                    corr=correl(before-after,r0-r),external_gain_internal_loss=float(
                        ((before>after)&(r>r0)).mean()))
        sample["phase"]=causal.distance_phase(alt,y)
        sample["scale"]=causal.scales(alt,y)
        output[label]=sample
    return output

def propagation(join,reps=10000):
    mode="both"
    primary=join["proof"]["primary"]
    policy=O.policy(join,mode)
    shell_map=shell()
    rows=[];lag=[];parts={};intervals={};interventions={};scale=[];phase=[];forecasts=[]
    from . import diagnose
    obs=np.where(policy["action"][...,None]==0,join["inputs"][B.PLANS[0]][None],join["inputs"][B.PLANS[1]][None])
    for arm in B.MAIN:
        if not B.dense(arm):continue
        a=O.choose(O.pull(join,mode,arm,field=True),policy["action"])
        x=a["hidden"].reshape(8,-1,5,10,10)
        for panel in T.panels(mode):
            ix=join["subsets"][panel]
            y=join["hidden"][ix]
            p=x[:,ix]
            for q in causal.distance_phase(p,y):phase.append(dict(arm=arm,panel=panel,**q))
            for q in causal.scales(p,y):scale.append(dict(arm=arm,panel=panel,**q))
            if arm in B.SWITCHES or "Off" in a or "Single"in a:interventions[arm+"/"+panel]=changes(a,ix,p,y)
            mid=p[:,:,-1,3:7,3:7].reshape(8,len(ix),16)
            if arm=="Flow.Joint":
                parts[panel]=branches({k:v[:,ix]for k,v in a.items()},join["response"][ix],mid)
            if arm.startswith(("Scenarios.","Fiber.","Shelter.")):
                # Select only the observations the common policy purchased.
                # Thresholds in this table are batch ranks within a panel.
                for j,s in enumerate(B.SEEDS):
                    summary=diagnose.comparison(a["paths"][j,ix],a["weights"][j,ix],mid[j],
                                                join["response"][ix],obs[j,ix])
                    if arm.startswith("Shelter."):
                        summary.update(diagnose.empirical(mid[j],join["response"][ix],a["support"][j,ix]))
                    forecasts.append(dict(panel=panel,model=arm,seed=s,**summary))
            for l in (1,2,3,4,5,0):
                mask=shell_map==l if l else shell_map>=4
                pred=p[...,mask]
                target=y[...,mask]
                index=dict(method=arm,cohort=panel,depth=l or "center")
                lag.append(dict(**index,**aligned(pred,target)))
                if arm==primary and panel in T.SYSTEMS:
                    intervals[panel+"/"+str(l or "center")]=lag_bounds(pred,target,panel,join,reps)
                for j,t in enumerate(TIMES):
                    v=target[:,j]
                    q=pred[:,:,j]
                    r=float(T.rmse(q,v).mean())
                    h=float(T.rmse(0.,v).mean())
                    z=np.broadcast_to(v,q.shape)
                    rows.append(dict(**index,midpoint=t,rmse=r,hold=h,gain=float(R.ratio(r,h)),
                                     align=M.coherent(q,z),energy=float((q*q).sum()/max(1.e-24,(z*z).sum())),
                                     sign=float(((q*v)>0).mean())))
    return dict(depth=rows,lag=lag,phase=phase,scale=scale,scenarios=forecasts,parts=parts,uncertainty=intervals,interventions=interventions)


def lag_bounds(p,y,panel,join,reps=10000):
    # Paired intervals for the alignment difference. Identical forecast
    # vectors in all contrasts. The same PRNG keys as the main race.
    x=p[:,:,2:4]
    terms=[]
    for i in (-1,0,1):
        v=np.broadcast_to(y[:,2+i:4+i],x.shape)
        terms.extend([(x*v).sum((2,3)),(v*v).sum((2,3))])
    terms.append((x*x).sum((2,3)))
    q=np.stack(terms)
    weights=T.weights(panel,T.metadata(join),reps)
    sw=R.weights(np.arange(8),reps,np.random.default_rng(76519))
    bounds={}
    for k,v in weights.items():
        a=(q.reshape(-1,q.shape[-1])@v.T).reshape(7,8,reps)
        for label,j in (("previous",0),("later",4)):
            def sim(n):return a[n]/np.sqrt(np.maximum(a[n+1]*a[6],1.e-50))
            delta=sim(j)-sim(2)
            bounds[label+"_"+k]=R.bounds(delta.mean(0))
            bounds[label+"_"+k+"_seed"]=R.bounds((delta.T*sw).sum(1))
    return bounds
