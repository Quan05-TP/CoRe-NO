"""Post-lock decision diagnostics on PREDEFINED actions only.

The primary prediction is never replaced. Evaluate all acquired cases
and do not condition risk on success or on a released action.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from . import (recover as R,compare as B,tournament as T,outcomes as P,select as D,
               curvature as C,paired_risk as Q,run as U,offset,revealtest,reveals,relay)

def corr(x,y):
    x=x-x.mean()
    y=y-y.mean()
    v=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.sum(x*y)/v)if v>0 else ""

def check_actions(y,p,b):
    x=C.actions(p)
    q=Q.rms(y)
    e=Q.rms(y[:,None]-x)
    r=Q.rms(x)
    g=(q[:,None]-e)
    h=np.divide(g,r,where=r>1.e-25,out=np.zeros_like(g))
    if np.any(abs(h)>1.0000005):raise ValueError("triangle")
    lo=b[:,:,8]
    hi=b[:,:,9]
    j=np.arange(len(y))
    allacts=[]
    for k,t in enumerate(C.OPTIONS):
        hit=g[:,k]>0
        a=lo[:,k]
        d=hi[:,k]
        u=h[:,k]
        group=b[:,k,11]
        vals=b[:,k,10]
        score=r[:,k]*a
        # Plug-in approximations to conditional expectations. An
        # observation outside a moment interval is not a coverage error.
        allacts.append(dict(action=t,mu=u.mean(),predicted=vals.mean(),
                loss=np.mean((u-vals)**2),base_loss=np.mean(u*u),brier=np.mean((group-hit)**2),
                direct_lo=b[:,k,4].mean(),direct_hi=b[:,k,5].mean(),
                jensen=b[:,k,6].mean(),secant=b[:,k,7].mean(),low=a.mean(),high=d.mean(),
                loss_minimum=np.mean((u-a)**2),width=np.mean(d-a),
                below=max(0.,float(np.mean(a-u))),above=max(0.,float(np.mean(u-d))),
                outer_width=np.mean(b[:,k,5]-b[:,k,4]),
                score_below=max(0.,float(np.mean(score-g[:,k]))),
                score_above=max(0.,float(np.mean(g[:,k]-d*r[:,k]))),
                hit=hit.mean(),prob=group.mean(),auc=R.auc(group,hit),
                auc_low=R.auc(a,hit),corr=corr(vals,u),corr_low=corr(a,u),
                fraction_outside=((a>1.)|(d< -1.)).mean(),actual_gain=Q.gain(e[:,k].mean(),q.mean())))
    records=[]
    actions={"direct":b[:,:,10],"simple":b[:,:,4],"jensen":b[:,:,6],"bounded":lo}
    for key,s in actions.items():
        cost=s*r
        k=cost.argmax(1)
        accepted=cost[j,k]>0.
        result=R.count_cost(q,e[j,k],accepted)
        counts={"fraction_"+t:np.mean((k==l)&accepted)for l,t in enumerate(C.OPTIONS)}
        records.append(dict(method=key,estimated=np.maximum(cost[j,k],0.).mean(),**result,**counts))
    return allacts,records

def pair_assay(earlier,later,truth,head,moment):
    # Physical units, only fixed measured layouts. Two cuts. The routed
    # result is excluded here since the route itself can encode later data.
    old,act,y=map(lambda z:torch.as_tensor(z,dtype=torch.float64),(earlier,later,truth))
    shell=relay.regions("cpu")[1]
    T0=reveals.frame_basis().double()
    sig=lambda q:reveals.signature(q,T0)
    records=[]
    for cut,k in enumerate((2,4)):
        f=old[:,cut]
        q=reveals.value_pair(f[:,P.CENTER],act[:,P.CENTER],y[:,P.CENTER])
        v=reveals.depth_value(f,act,y,shell)
        u=reveals.value_pair(sig(f),sig(act),sig(y)).flatten(1)
        realized=torch.cat((q,v,u),1)
        model=torch.tensor(np.column_stack([head[:,cut],moment[:,cut]]),dtype=torch.float64)
        areas=["core"]+["ring"+str(i+1)for i in range(5)]+["component"+str(i+1)for i in range(5)]
        for j,(i,l)in enumerate([(0,1),*[(2+a,7+a)for a in range(5)],*[(12+2*a,13+2*a)for a in range(5)]]):
            if (realized[:,i].abs()>realized[:,l]+1.e-5).any():raise ValueError("revision")
            for item,h in [("benefit",i),("revision",l)]:
                est=model[:,h]
                observed=realized[:,h]
                stats=revealtest.evaluate(est,observed)
                scores=dict(zip(("predicted","actual","corr","gap","mse","zero_mse","agree"),stats))
                scores.update(variance=float(observed.var(unbiased=False)),
                        auc=R.auc(est.numpy(),observed.numpy()>0.),
                        inconsistent=float((model[:,i].abs()>model[:,l]).double().mean()))
                records.append(dict(cut=k,area=areas[j],quantity=item,**scores))
    return records

def options(y,p,f):
    # Force array = raw(16), selected coordinates(2), three estimated
    # benefits, initial coordinates(2), action unit(1).
    raw=f[:,:16]
    coord=f[:,16:18]
    improvement=f[:,18:21]*f[:,23:24]
    initial=f[:,21:23]
    unit=f[:,23:24]
    actual=Q.rms(y-p)
    start=Q.rms(y-raw)
    base=Q.rms(y)
    amt=Q.rms(p)
    np.testing.assert_allclose(initial*unit,np.stack((abs(raw.mean(1)),raw.std(1)),1),
                               rtol=1.e-4,atol=2.e-7)
    np.testing.assert_allclose(np.linalg.norm(coord,axis=1)*unit[:,0],amt,rtol=2.e-4,atol=2.e-7)
    difference=start-actual
    extra=improvement.max(1)-improvement[:,1]
    return dict(original=Q.gain(start.mean(),base.mean()),applied=Q.gain(actual.mean(),base.mean()),
         versus_raw=Q.gain(actual.mean(),start.mean()),abstain=(amt==0).mean(),
         revised=(np.abs(p-raw).max(1)>1.e-8).mean(),hurt=(difference<0).mean(),
         helped=(difference>0).mean(),predicted_extra=extra.mean(),actual_extra=difference.mean(),
         corr=corr(extra,difference),level_flipped=(p.mean(1)*raw.mean(1)<0.).mean(),
         detail_negative=(coord[:,1]<0.).mean(),correction=Q.rms(p-raw).mean(),
         ratio_raw=R.divide(Q.rms(raw).mean(),base.mean()),ratio=R.divide(amt.mean(),base.mean()))

def signs(y,p,c):
    odd,even,q=c[:,:16],c[:,16:32],c[:,32:]
    used=odd+q*even
    logged={"deployed":p,"odd":odd,"even":even,"native":odd+even,
            "reverse":odd-even,"symmetric_law":used}
    # Equally likely gauge reversals at FIXED layout with the
    # **paired** transformed response. Only the odd and symmetric-law
    # actions are exactly equivariant by construction.
    signal=Q.rms(y)
    err=lambda k:Q.rms(y-k)
    g=lambda h:Q.gain(h.mean(),signal.mean())
    invg=g(.5*(err(odd+even)+err(odd-even)))
    a=err(odd+even)
    b=err(odd-even)
    result=dict(even_norm=R.divide(Q.rms(even).mean(),signal.mean()),
                odd_norm=R.divide(Q.rms(odd).mean(),signal.mean()),
                reflected_pair=invg,q_mean=q.mean(),q_abs=np.abs(q).mean(),
                corr=corr(q[:,0],b-a),native_advantage=(a<b).mean(),
                q_choice=((q[:,0]>0)==(a<b)).mean())
    for k,v in logged.items():result["gain_"+k]=g(err(v))
    return result

def process(root,Y,groups,choice,names):
    torch.set_num_threads(1)
    y=Y[:,P.CENTER]
    detail=[]
    release=[]
    actions=[]
    force=[]
    partial=[]
    polarity=[]
    u,_=T.controls(root)
    for arm in names:
        for seed in B.SEEDS[:1]if arm in B.M.CLOSED else B.SEEDS:
            if arm in B.M.CLOSED:
                data=dict(pred=T.route(np.stack([u[m,arm] for m in B.MODES]),choice))
            else:
                keys=["pred"]
                if arm in U.EXTENDED:keys.append("bound")
                if arm in U.BALANCED:keys.append("force")
                if arm in U.POLAR:keys.append("components")
                data=R.arrays(root,arm,seed,choice,keys)
            for key,q in groups.items():
                j=q.ravel()
                start=dict(panel=key,arm=arm,seed=seed)
                a=data["pred"][j]
                detail.append(dict(**start,**offset.summary(y[j],a)))
                if arm in U.EXTENDED:
                    x,v=check_actions(y[j],a,data["bound"][j])
                    actions.extend(dict(**start,**r)for r in x)
                    release.extend(dict(**start,**r)for r in v)
                if arm in U.BALANCED:
                    force.append(dict(**start,**options(y[j],a,data["force"][j])))
                if arm in U.POLAR:
                    polarity.append(dict(**start,**signs(y[j],a,data["components"][j])))
            if arm in U.ORDERED:
                for mode in B.MODES:
                    f=root/"trial"/(D.name(seed,mode,arm)+".npz")
                    with np.load(f,allow_pickle=False)as d:
                        a=d["fields"][:,0].astype(float)
                        b=d["old"].astype(float)
                        m=d["moment"].astype(float)
                        h=d["decision"].astype(float)
                    for key,q in groups.items():
                        j=q.ravel()
                        start=dict(panel=key,layout=mode,arm=arm,seed=seed)
                        parts=pair_assay(b[j],a[j],Y[j],h[j],m[j])
                        partial.extend(dict(**start,**r)for r in parts)
        print(arm,len(detail),len(partial),flush=True)
    return dict(texture=detail,quadrature=actions,actions=release,force=force,reveals=partial,polarity=polarity)

def score(root,pin,out,work):
    _,Y,groups,choice,_,names=T.evidence(root,pin,out,work)
    out.mkdir(parents=True,exist_ok=True)
    for k,v in process(root,Y,groups,choice,names).items():T.table(out/(k+".csv"),v)

if __name__=="__main__":score(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
