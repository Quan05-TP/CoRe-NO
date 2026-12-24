"""Separate accuracy, recoverability and the value of propagation."""
from pathlib import Path
import sys,csv
import numpy as np
from . import analysis_risk as T
from .analysis_risk import R,B,L,rms,gain
from observatory.h22 import diagnose as D,offset as O,recover
from observatory.h22 import shells

ACTIONS=("hold","level","detail","negated_mean","earlier_level","earlier")
DUAL=("hold","level_error","texture_error","flip")


def classify(y,a,p,benefit,other,denom):
    # Probability of strict advantage and benefit in the action unit.
    # A rejected action uses the named simpler prediction, including
    # its error in the risk of the decision policy.
    if not (y.shape==a.shape==other.shape and p.shape==benefit.shape==denom.shape==(len(a),)):
        raise ValueError("event shape")
    c=rms(y-a)
    b=rms(y-other)
    win=b>c
    actual=(b-c)/np.maximum(denom,1.e-35)
    ids=np.minimum(np.floor(p*10).astype(int),9)
    freqs=[]
    ece=0.
    for k in range(10):
        mask=ids==k
        if not np.any(mask):continue
        q=float(p[mask].mean())
        v=float(win[mask].mean())
        ece+=abs(q-v)*mask.mean()
        freqs.append(dict(bin=k,n=int(mask.sum()),prob=q,success=v,
                   predicted=benefit[mask].mean(),realized=actual[mask].mean()))
    stat=dict(n=len(y),success=win.mean(),ties=(b==c).sum(),rate=p.mean(),
           brier=((p-win)**2).mean(),auc=recover.auc(p,win),ece=ece,
           relative_gain=actual.mean(),predicted=benefit.mean(),
           mae=np.mean(np.abs(actual-benefit)),risk=c.mean(),base=b.mean(),
           risk_reduction=gain(c.mean(),b.mean()))
    rules=[]
    for key,mask in (("probability",p>.5),("value",benefit>0.),("both",(p>.5)&(benefit>0.))):
        rules.append(dict(rule=key,**recover.count_cost(b,c,mask)))
    return stat,freqs,rules


def events(y,v,sd,speed):
    a=v["timed"]
    p,u=v["valid"].T
    yield "cal","hold",classify(y,a,p,u,np.zeros_like(a),np.maximum(rms(a),sd*1.e-10))
    if "judgement"not in v:return
    scores=v["judgement"]
    value,prob=np.split(scores,2,1)
    level=a.mean(1,keepdims=True)
    texture=a-level
    if scores.shape[1]==12:
        early=v["fields"][:,B.CENTER-100]
        candidates=[np.zeros_like(a),a-texture,texture,texture-level,
                    np.broadcast_to(early.mean(1,keepdims=True),a.shape),early]
        for i,(label,b)in enumerate(zip(ACTIONS,candidates)):
            yield "head",label,classify(y,a,prob[:,i],value[:,i],b,np.maximum(rms(a-b),sd*1.e-8))
    else:
        if scores.shape[1]!=8:raise ValueError("event")
        z=np.zeros_like(a)
        avg=y.mean(1,keepdims=True)
        t=np.broadcast_to(avg,a.shape)
        u=np.broadcast_to(level,a.shape)
        denom=.037*sd+speed+rms(y)
        for i,(truth,x,b)in enumerate([(y,a,z),(t,u,z),(y-t,texture,z),(y,a,-a)]):
            yield "dual",DUAL[i],classify(truth,x,prob[:,i],value[:,i],b,denom)


def contacts(y,v,sd):
    d=v["decision"]
    action,scale,expect,whole=d.T
    left=v["local"][:,B.CENTER]
    end=v["full"][:,B.CENTER]
    delta=end-left
    unit=rms(delta)+.055*rms(left)+1.e-6*sd
    # Keep head outputs in their standardized unit. Very small actions
    # can hit the model's 1e-8 norm floor on the input-normalized scale.
    norm=np.maximum(rms(delta),sd*1.e-8)
    mgn=np.maximum(rms(left),sd*1.e-8)
    unit=norm+.055*mgn+1.e-6*sd
    # Physical values were rounded after multiplication by the row unit.
    discrepancy=np.max(np.abs(scale-norm/unit))
    yt=v["timed"]
    optimal=np.sum((y-left)*delta,1)/np.maximum(1.e-35,np.sum(delta*delta,1))
    gamma=optimal.clip(0.,1.)
    best=left+gamma[:,None]*delta
    midpoint=left+.5*delta
    reversed_=left+(1.-action[:,None])*delta
    g=lambda a:rms(y-a)
    y0,y1,ys=g(left),g(end),g(yt)
    oracle=g(best)
    atol=6.e-6*np.maximum.reduce((sd,rms(y),rms(left),rms(end)))+1.e-13
    if np.any(oracle>np.minimum.reduce([y0,y1,ys])+atol):raise ValueError("projection")
    ref=rms(y)
    actual=(y0-ys)/unit
    complete=(y0-y1)/unit
    stat=dict(n=len(y),zero=(action==0.).mean(),full=(action==1.).mean(),
          middle=((action>0.)&(action<1.)).mean(),action=action.mean(),
          optimal=gamma.mean(),action_mae=np.abs(gamma-action).mean(),
          hold=ref.mean(),chosen=ys.mean(),left=y0.mean(),right=y1.mean(),
          mid=g(midpoint).mean(),reverse=g(reversed_).mean(),oracle=oracle.mean(),
          reduction_left=gain(ys.mean(),y0.mean()),reduction_right=gain(ys.mean(),y1.mean()),
          reduction_hold=gain(ys.mean(),ref.mean()),reduction_mid=gain(ys.mean(),g(midpoint).mean()),
          headroom_pts=100.*(ys.mean()-oracle.mean())/ref.mean(),
          path_limit_pts=gain(oracle.mean(),ref.mean()),
          reduction_reverse=gain(ys.mean(),g(reversed_).mean()),
          success=(y0>ys).mean(),pred_success=(expect>0.).mean(),
          positive_full=(y0>y1).mean(),pred_positive_full=(whole>0.).mean(),
          action_sign_agreement=np.mean((whole>0.)==(y0>y1)),
          expect=expect.mean(),actual=actual.mean(),error=np.mean(np.abs(expect-actual)),
          full_expect=whole.mean(),full_actual=complete.mean(),full_error=np.mean(np.abs(whole-complete)),
          null_mass=v["weights"][:,-1].mean(),scale_gap=discrepancy)
    bins=[]
    for name,xx,yy in (("chosen",expect,actual),("full",whole,complete)):
        bucket=np.clip(np.floor(10.*xx).astype(int),-10,9)
        for i in sorted(np.unique(bucket)):
            select=bucket==i
            bins.append(dict(candidate=name,bin=i,n=int(select.sum()),
                 estimate=xx[select].mean(),actual=yy[select].mean(),
                 success=(yy[select]>0.).mean(),action=action[select].mean()))
    return stat,bins


def profile(y,fields):
    val=D.increment(fields,y)
    phase=[]
    cross=[]
    for kind in ("all","texture"):
        for i,q in enumerate(val[kind]["single"]):
            phase.append((kind,i+1,i+1,q))
        order=[(i+1,j+1)for i in range(4)for j in range(i+1,5)]
        for (i,j),q in zip(order,val[kind]["pair"]):phase.append((kind,i,j,q))
    # Derive each spatial scale from the forecast and label independently.
    # Separate cumulative means, consecutive differences, texture and
    # signed transitions. Include every time and the final interval.
    def features(u):
        a=u.reshape(-1,5,10,10)
        out={}
        for k in (10,8,6,4):
            q=(10-k)//2
            small=a[:,:,q:q+k,q:q+k].reshape(len(a),5,-1)
            avg=small.mean(2)
            out[f"mean{k}"]=avg
            out[f"texture{k}"]=small-avg[:,:,None]
            if k<10:
                old=out[f"mean{k+2}"]
                out[f"difference{k}"]=avg-old
                out[f"change{k}"]=np.diff(avg-old,axis=1)
                # Time-asymmetric association at neighboring scales.
                out[f"lead{k}"]=avg[:,1:]*old[:,:-1]-old[:,1:]*avg[:,:-1]
        return out
    true=features(y)
    pred=features(fields)
    for label,t in true.items():
        a=pred[label]
        for period in ("all","end"):
            x,z=(a,t) if period=="all"else (a[:,-1],t[:,-1])
            cross.append(dict(feature=label,period=period,**shells.contrast(x,z)))
    row=[]
    for kind,i,j,q in phase:
        re,im,ratio,skill=q
        row.append(dict(scope=kind,near=i,far=j,real=re,imag=im,power=ratio,skill=100.*skill,
                    coherence=np.hypot(re,im),angle=np.degrees(np.arctan2(im,re))if re or im else ""))
    return row,cross



def blocks(root,sim,pack,pin,out):
    X,Y,groups,choice,adv=T.read(root,pin,sim,pack)
    target=Y[:,B.CENTER]
    receipts=np.stack([B.geometry(k)[1]for k in R.MODES])
    layouts=[choice,choice*0,choice*0+1]
    obs=[np.take_along_axis(X,receipts[l],1).astype("f8")for l in layouts]
    meta=[(x.std(1).clip(1.e-8),rms(x[:,:8]-x[:,8:16]))for x in obs]
    for arm in L.NEURAL:
        for seed in R.SEEDS:
            # One verified read per file per analysis. Support batching at
            # scoring only. Predictions never share information with another row.
            files=[T.load(root,arm,mode,seed)[1]for mode in R.MODES]
            pilot={k:T.route(np.stack([f[k]for f in files]),choice)for k in files[0]}
            for d,(nm,v)in enumerate(zip(T.DESIGNS,[pilot,*files])):
                sd,speed=meta[d]
                for key,group in groups.items():
                    q=group.ravel()
                    b=dict(arm=arm,seed=seed,design=nm,panel=key)
                    yield b,Y[q],{k:a[q]for k,a in v.items()},sd[q],speed[q]
        print(arm,flush=True)


def rows(b,Y,v,sd,speed):
    y=Y[:,B.CENTER]
    yield "offset",dict(**b,**O.summary(y,v["timed"]))
    for head,name,(stat,freqs,rules)in events(y,v,sd,speed):
        meta=dict(**b,head=head,comparison=name)
        yield "event",dict(**meta,**stat)
        for q in freqs:yield "bins",dict(**meta,**q)
        for q in rules:yield "release",dict(**meta,**q)
    if "decision"in v:
        stat,data=contacts(y,v,sd)
        yield "action",dict(**b,**stat)
        for q in data:yield "accuracy",dict(**b,**q)
    if "fields"in v:
        p,s=profile(Y,v["fields"])
        for q in p:yield "phase",dict(**b,**q)
        for q in s:yield "scale",dict(**b,**q)


def run(root,pin,sim,pack,out):
    from contextlib import ExitStack
    if not (out/"design.json").exists()or R.doc(out/"design.json")["seal"]!=pin:
        raise ValueError("score the registered risks first")
    with ExitStack()as stack:
        sinks={}
        counts={}
        for v in blocks(root,sim,pack,pin,out):
            for k,row in rows(*v):
                if k not in sinks:
                    fp=stack.enter_context((out/(k+".csv")).open("x",encoding="utf8",newline=""))
                    sinks[k]=csv.DictWriter(fp,fieldnames=list(row),lineterminator="\n")
                    sinks[k].writeheader()
                    counts[k]=0
                if any(isinstance(x,(np.floating,float))and not np.isfinite(x)for x in row.values()):
                    raise ValueError((k,"nonfinite"))
                sinks[k].writerow(row)
                counts[k]+=1
    n=len(R.SEEDS)*len(T.DESIGNS)*len(T.PANEL)
    if counts["action"]!=n*sum(arm in R.Z.RULES for arm in L.NEURAL):raise ValueError("action count")
    if counts["phase"]!=n*len(R.DENSE)*30:raise ValueError("phase count")
    if counts["offset"]!=n*len(L.NEURAL):raise ValueError("offset count")
    print(counts,flush=True)


if __name__=="__main__":
    L.setup()
    run(Path(sys.argv[1]),sys.argv[2],*map(Path,sys.argv[3:6]))
