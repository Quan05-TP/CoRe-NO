"""Signed motion recovery, selective reconstruction and value-of-information checks."""
import numpy as np
from . import panels_score as ps,contest,resample as rs,formal,protocol as P,mechanism,recovery,seal
from .ranges import read

def plan_scores(y,x,table,action,values,sourcebest,labels):
    if action.shape!=table.shape[:2] or values.shape!=table.shape[:-1]:raise ValueError("actions")
    m,s,k=values.shape
    risk=contest.rmse(table,y[None,:,None])
    hold=contest.rmse(0,y)
    deployed=ps.select(action,risk)
    constant=risk.mean((0,1))
    random=risk.mean(2)
    best=int(constant.argmin())
    gain=hold[None,:,None]-risk
    # The denominator is never available to a deployed policy.
    size=x.astype(float).std(-1)
    denom=hold+.25*size
    normalized=(gain/np.maximum(denom[None,:,None],1.e-8)).clip(-2.,1.)
    reg=values-normalized
    regret=deployed-risk.min(2)
    s0=ps.select(np.broadcast_to(sourcebest[:,None],action.shape),risk)
    scores=[]
    signal=[]
    for i in range(k):
        for j in range(i):
            a=values[:,:,i]-values[:,:,j]
            b=normalized[:,:,i]-normalized[:,:,j]
            scores.append(np.mean((a*b>0)+.5*(a*b==0)))
            signal.append(mechanism.coherent(a-a.mean(1,keepdims=True),b-b.mean(1,keepdims=True)))
    return dict(actions=labels,counts=np.bincount(action.ravel(),minlength=k).tolist(),
        n=s,seeds=m,chosen=float(deployed.mean()),uniform=float(random.mean()),fixed=constant.tolist(),
        vs_hold=float(rs.ratio(deployed.mean(),hold.mean())),best_layout=labels[best],
        vs_fixed=float(rs.ratio(deployed.mean(),constant.min())),vs_uniform=float(rs.ratio(deployed.mean(),random.mean())),
        source_best=float(s0.mean()),vs_source=float(rs.ratio(deployed.mean(),s0.mean())),
        oracle=float(risk.min(-1).mean()),regret=float(regret.mean()),hit=float((regret<=1.e-12).mean()),
        pairwise_correct=float(np.mean(scores)),centered_corr=float(np.mean(signal)),
        policy_mse=float(np.mean(reg*reg)),avg_value=values.mean((0,1)).tolist(),
        actual=normalized.mean((0,1)).tolist())

def quality(join,mode,idx,rows,priors,policy):
    y=join["response"][idx]
    data={}
    action=policy["action"]
    arms=P.NEURAL if mode=="both" else P.STRICT
    for arm in (*arms,*P.CLOSED):
        p=ps.choose(rows,action,arm)[:,idx]
        entry=dict(signal=mechanism.signed_metrics(p,y))
        if arm in arms:
            prob=ps.choose(rows,action,arm,"prob")[:,idx]
            sd=ps.choose(rows,action,arm,"scale")[:,idx]
            a,b=[priors[n,arm]for n in P.PLANS]
            prior=np.where(action[:,idx,None]==0,a[:,None],b[:,None])
            entry["modal"]=mechanism.classify(p,prob,y,prior)
            error=contest.rmse(p,y)
            sigma=np.sqrt(np.mean(sd**2,axis=-1))
            corr=mechanism.coherent(sigma-sigma.mean(1,keepdims=True),error-error.mean(1,keepdims=True))
            entry["error_correlation"]=corr
            levels=[]
            order=np.argsort(sigma,axis=1)
            held=contest.rmse(y,0.)
            for frac in (.1,.25,.5,.75,1.):
                ids=order[:,:max(1,int(frac*len(idx)))]
                b0=np.arange(len(ids))[:,None]
                observed=error[b0,ids]
                mask=np.zeros_like(error,dtype=bool)
                mask[b0,ids]=True
                full=np.where(mask,error,held)
                levels.append(dict(share=frac,accepted_risk=float(observed.mean()),
                         accepted_gain=float(rs.ratio(observed.mean(),held[ids].mean())),
                         all_gain=float(rs.ratio(full.mean(),held.mean()))))
            entry["coverage"]=levels
        data[arm]=entry
    return data

def episodes(join,mode,idx,rows,policy):
    y=join["response"][idx]
    labels=P.ACQUISITION if mode=="channel" else P.PLANS
    best=[]
    for i in range(8):
        data=seal.doc(join["root"]/f"weights/policy/{mode}_{i}.json")
        best.append(np.argmax(data["design_training_means"]))
    x=join["inputs"][P.PLANS[0]][idx,:16]
    args=(policy["action"][:,idx],policy["value"][:,idx],np.array(best),list(labels))
    q=dict(proxy=plan_scores(y,x,policy["proxy"][:,idx],*args))
    if mode!="channel":
        for arm in (P.PRIMARY,"Orbit","Trace","FullAKR","Dispatch.Soft"):
            table=np.stack([rows[k][arm]["raw"][:,idx] for k in P.PLANS],2)
            q[arm]=plan_scores(y,x,table,*args)
    return q

def motion(join):
    d=join["root"]/"pred"/"temporal"
    idx=join["inv"][:673]
    order=(idx[:,None]*7+np.arange(7)).ravel()
    choice=np.stack([read(d/f"actions_{s}.npz")["action"][order]for s in range(8)])
    result={}
    for arm in (*P.REPLAY,"Trace","TraceJ0"):
        p=[]
        for name in P.PLANS:
            if arm in P.REPLAY:
                parts=[read(d/(formal.key("both",name,seed,arm)+".npz"))["raw"]for seed in P.SEEDS]
                mat=np.stack(parts)
            else:mat=np.broadcast_to(read(d/f"trace_{name}.npz")[arm],(8,4711,16))
            p.append(mat[:,order].astype(float))
        act=np.where(choice[:,:,None]==0,p[0],p[1])
        for policy,mat in zip(("Active",*P.PLANS),(act,*p)):
            for name,ids in join["subsets"].items():
                if name=="Maze":continue
                y=join["windows"][ids]
                x=mat.reshape(8,673,7,16)[:,ids]
                row=recovery.temporal(x,y)
                row["by_cutoff"]=rs.ratio(contest.rmse(x,y).mean((0,1)),
                                           contest.rmse(y,0.).mean(0)).tolist()
                result[policy+"/"+name+"/"+arm]=row
    return result

def full(join):
    summary={}
    for mode in ("both","flow","wave","channel"):
        actions=ps.policies(join,mode)
        if mode!="channel":
            rows,prior=ps.readers(join,mode)
        else:rows=prior=None
        for name in contest.subsets(mode):
            if mode=="channel"and name=="Maze":continue
            idx=join["subsets"][name]
            dest=mode+"/"+name
            details=episodes(join,mode,idx,rows,actions)
            summary[dest]=dict(acquisition=details)
            if mode!="channel":
                summary[dest]["methods"]=quality(join,mode,idx,rows,prior,actions)
                summary[dest]["neighbors"]={k:recovery.empirical(
                   join["inputs"][k][idx],join["response"][idx],join["block"][idx],
                   join["initial"][idx],rows[k][P.PRIMARY]["prob"][:,idx])for k in P.PLANS}
        del rows,prior
    return dict(quality=summary,motion=motion(join),counterexamples=recovery.certificate())
