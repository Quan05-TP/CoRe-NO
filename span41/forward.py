"""Frozen readings to predictions. No hidden labels are available here."""
import os,json,time
from pathlib import Path
import numpy as np
import torch
from relay35 import study,guard
from reach33 import innovation
from frontier36 import decision as Q,risk,trust,margin,prepare as P
from pulse38 import witness,paths,admissible
from . import deploy as D,stream,pilot,policy

from .protocol import (ADJUST,NATURAL,DETAIL,EXPERIMENT,AUDIT,TWOSTAGE,
                       ORDER,STANDALONE,STAT,PHASE,columns,plans,target,
                       SIZES,FROZEN,AUX)


def restore(stem,meta):
    value=json.loads(stem.with_suffix(".json").read_bytes())
    assert all(value[k]==v for k,v in meta.items())
    assert P.filehash(stem.with_suffix(".npz"))==value["digest"]
    return value


def save(stem,meta,preds,params,seconds,gpu,ref=None):
    names=columns(meta["model"])
    assert set(preds)==set(names) and set(params)==set(STAT+(AUX if meta["model"]=="Free"else ()))
    payload={k:preds[k].double().cpu().numpy()for k in names}
    payload.update({k:params[k].double().cpu().numpy()for k in params})
    rows=meta["records"]
    if meta['model'] in D.MODELS:
        assert ref is not None and isinstance(ref,tuple)
        ref,strip=ref
        payload['Strip']=strip.float().cpu().numpy()
        assert np.array_equal(payload['Native'],payload['Strip'][:,guard.D.I.CORE])
    for k,v in payload.items():
        assert v.shape==(rows,SIZES.get(k,16)),(k,v.shape)
        assert np.isfinite(v).all(),k
    tmp=stem.with_suffix(".tmp"+str(os.getpid()))
    with tmp.open("wb")as f:np.savez(f,**payload)
    out=stem.with_suffix(".npz")
    os.replace(tmp,out)
    audit={k:float(np.max(np.abs(v)))for k,v in payload.items()}
    info=dict(meta,digest=P.filehash(out),columns=list(names),maxima=audit,
              seconds=seconds,gpu=gpu,ref=ref)
    P.receipt(stem.with_suffix(".json"),info)
    return info


def network(net,x,center):
    return torch.cat([net(t)[0].index_select(1,center)/40. for t in x.split(384)])


def batch(net,x):
    # The same physical imputation is used for all four coordinate
    # views. A no-update early head is a separate, weaker control.
    assert not net.enc.full
    if net.kind.startswith("Branch"):
        h,obs,sign,t=net.features(x)
        _,mean,_,_,_,_=net.joint(h)
    else:
        z=net.parameters_before_reveal(x)
        mean,sign,t,obs=z[1],z[7],z[8],z[9]
    use=net.enc.probe[0]
    ref=net.enc.ref[0]
    order=torch.sort(use).values
    idx=torch.argsort(torch.searchsorted(order,net.enc.probe.contiguous()),dim=-1)
    def physical(v):
        a=v.gather(2,idx[None].expand(len(x),-1,-1))
        comb=(a*sign).sum(1)/sign.square().sum(1).clamp_min(.5)
        return comb.index_select(1,torch.searchsorted(order,use.contiguous()))*t
    past=x.index_select(1,ref)
    observed=x.index_select(1,use)
    impute=past+physical(mean)
    a=net(x)[1][1]
    b=net(x.index_copy(1,use,impute))[0]
    c=net(x.index_copy(1,use,2.*impute-observed))[0]
    err=(past+physical(obs)-observed).abs()/(1.+observed.abs())
    return a,b,c,err.amax()


def compute(fn,x,x2,scale,last,rows,net=None):
    r={}
    start=Q.stamp()
    v=fn(x)
    r["native"]=Q.stamp()-start
    begin=Q.stamp()
    alt=fn(x2)*scale
    r["contrast"]=Q.stamp()-begin
    begin=Q.stamp()
    repl=fn(x[-rows:].index_select(1,last))
    r["replace"]=Q.stamp()-begin
    begin=Q.stamp()
    offset=fn(x[-rows:]+.5)
    affine=fn(.1*x[-rows:]+.21)*10.
    r["units"]=Q.stamp()-begin
    assert v.shape==(len(x),16)and alt.shape==repl.shape==(rows,16)
    preds=dict(Native=v[-rows:],Contrast=alt,Replace=repl,Offset=offset,Affine=affine)
    if net is not None:
        begin=Q.stamp()
        values=list(zip(*(batch(net,t)for t in x[-rows:].split(384))))
        assert float(torch.stack(values[-1]).amax())<.0001
        for name,q in zip(AUDIT,values[:3]):
            preds[name]=torch.cat(q).index_select(1,net.core)/40.
        r["counterfactual"]=Q.stamp()-begin
        if net.kind.startswith("Flight"):
            begin=Q.stamp()
            try:
                for tag,flip,delay in zip(PHASE,(True,False,False),(0.,.5,-.5)):
                    net.frozen_flip=flip
                    net.frozen_delay=delay
                    preds[tag]=fn(x[-rows:])
            finally:
                net.frozen_flip=False
                net.frozen_delay=0.
            r["phase"]=Q.stamp()-begin
    return v,preds,r


def intervene(fn,net,x,preds,times,key):
    if key not in FROZEN:return
    begin=Q.stamp()
    try:
        for variant in FROZEN[key]:
            net.intervene=variant
            preds[variant]=fn(x)
    finally:
        net.intervene=None
    times["interventions"]=Q.stamp()-begin


def physical(x,bench,preds,params,n,times):
    begin=Q.stamp()
    trajectories=paths.predict(x.double(),paths.build(x.device,32768),batch=128)
    times["inversion"]=Q.stamp()-begin
    for keys,signals in zip((("Packet","Grid","Backward"),("Moving","SteadyGrid","Counter"),
                              ("Level","LevelFirst","LevelOld"),("Change","ChangeFirst","ChangeOld")),
                             trajectories+bench):
        for name,z in zip(keys,signals[:3]):
            preds[name]=z[n:]
    params["Reveal"]=torch.cat([v[n:]for b in bench for v in b[3:5]],1)
    params["Checks"]=torch.cat([b[-1][n:]for b in bench],1)
    params["Fit"]=torch.cat([b[-1][n:]for b in trajectories],1)


def decide(x,p,proposal,y,bench,name,preds,params,times):
    begin=Q.stamp()
    primary,certificate=admissible.predict(x,p,y,bench)["Safe"]
    times["supported"]=Q.stamp()-begin
    preds["Supported"]=primary
    params["Certificate"]=certificate
    begin=Q.stamp()
    roles=dict(WideKL="Strict",Nominal="Average",NoWitness="NoWitness")
    if name=="Free"or name in EXPERIMENT:
        roles.update(OneBand="NoBands",Nonnegative="Positive")
    rules=admissible.predict(x,p,y,bench,tuple(roles.values()))
    for variant,style in roles.items():preds[variant]=rules[style][0]
    times["alternatives"]=Q.stamp()-begin
    begin=Q.stamp()
    if name=="Free":proposal=bench[0][0]
    preds["Solo"]=admissible.predict(x,proposal,y,bench)["Safe"][0]
    times["solo"]=Q.stamp()-begin
    if name=="Free":physical(x,bench,preds,params,len(y),times)


def apply(cc,truth,xx,check,p1,p2,geom,name,preds,times,x,bench):
    n=len(check)
    y=check.index_select(1,geom[3])
    zero=name=="Free"
    begin=Q.stamp()
    lib=Q.library(cc,p1,truth,geom,"NoNet"if zero else "Full")
    times["fit"]=Q.stamp()-begin
    begin=Q.stamp()
    forecast,stats=Q.action(xx,p2,lib,geom,"NoNet"if zero else "Full")
    times["point"]=Q.stamp()-begin
    begin=Q.stamp()
    a,b,e=trust.verify(xx,forecast,stats,y)
    times["assess"]=Q.stamp()-begin
    preds.update(Full=forecast[n:],Verify=a,Robust=b)
    begin=Q.stamp()
    fields,factors=margin.predict(xx,forecast,stats,y,("Margin","Hard"))
    preds.update(Margin=fields[0],Hard=fields[1])
    times["margin"]=Q.stamp()-begin
    params=dict(Posterior=stats[n:],Evidence=e,Scale=torch.cat(factors.unbind(0),1))
    decide(x,forecast,p2,y,bench,name,preds,params,times)
    def suffix(ctx):
        return tuple(tuple(v[n:]for v in z)for z in ctx)
    test=suffix(xx)
    for k in ("Model","Identified"):
        begin=Q.stamp()
        preds[k]=Q.legacy(cc,p1,truth,test,p2[n:],"NoNet" if zero else k,geom,k=="Model")
        times[k]=Q.stamp()-begin
    if zero or name in EXPERIMENT:
        for style in DETAIL:
            begin=Q.stamp()
            aux=Q.library(cc,p1,truth,geom,style)
            preds[style]=Q.action(test,p2[n:],aux,geom,style)[0]
            times[style]=Q.stamp()-begin
    return params


def numerical(name,bank,cal,labels,geom):
    from continuum25 import numerical as N
    from transport28 import blocks
    if name=="Nystrom" and not getattr(N,"_padded",False):
        blocks.install(N)
        N._padded=True
    g=geom[3]
    x,y=cal
    rows=[v.flatten(0,1)for v in bank]
    train=[(v[:,:75].contiguous(),v[:,75:].index_select(1,g))for v in rows]
    val=[(x[labels==i],y[labels==i].index_select(1,g)) for i in range(int(labels.max())+1)]
    fn=(N.ridge,N.nystrom,N.stack)[ORDER.index(name)](train,val,Q.MODE)
    return lambda z:torch.cat([fn(t)for t in z.split(4096)])


def data(x,cal,val,device):
    past=torch.as_tensor(innovation.geometry()["past"],device=device)
    contrast,mul=guard.units(x)
    query=torch.as_tensor(x,device=device)
    x2=torch.as_tensor(contrast,device=device)
    scale=torch.as_tensor(mul,device=device)
    return torch.cat((cal[0],val[0],query)),x2,scale,past


def common(bank,law,cal,val,labels,device,tiny=False):
    begin=Q.stamp()
    prior=Q.priors(bank,device,tiny)
    memo=Q.likelihood(law,labels)
    t1=Q.stamp()
    cc=Q.context(cal[0],prior,memo)
    t2=Q.stamp()
    xx=Q.context(val,prior,memo)
    end=Q.stamp()
    bench=witness.predict(val.double(),witness.prepare(n=256,m=192,device=device))
    return cc,xx,bench,dict(libraries=t1-begin,source=t2-t1,cases=end-t2,witness=Q.stamp()-end)


@torch.no_grad()
def run(home,root,slot,code,bank,digest,readings):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    t0=time.time()
    device="cuda"
    path=home/"external41"/"readings.npy"
    assert P.filehash(path)==readings
    x=np.load(path,allow_pickle=False)
    assert x.shape==(D.RECORDS,75) and x.dtype==np.float32 and np.isfinite(x).all()
    law,cal,val,labels,names=stream.calibration(P.paths(D.source(home)),root=root)
    partition=D.tensors((*law,*cal,*val,labels))
    g=risk.geometry(device)
    inputs,norm,scale,past=data(x,cal,val,device)
    n=len(cal[0])
    print("predict",slot,inputs.shape,time.time(),flush=True)
    cc,xx,bench,cost=common(bank,law,cal,val=inputs[n:],labels=labels,device=device)
    phases=policy.shared(inputs[n:],cost)
    print("shared",slot,cost,time.time(),flush=True)
    ref=dict(code=code,source=digest,slot=slot,readings=readings,records=len(x))
    folder=root/"out"/str(slot)
    folder.mkdir(parents=True,exist_ok=True)
    faults=[]
    for i,(key,clock)in enumerate(plans(slot)):
        try:
            stem=target(root,slot,key,clock)
            static=clock=="static"
            src=D.path_for(root,key,slot)
            weights=None if static else D.recover(src,code,key,slot,digest)["weights"]
            meta=dict(ref,model=key,clock=clock,weights=weights)
            if stem.with_suffix(".json").is_file():
                restore(stem,meta)
                print("found",slot,key,clock,flush=True)
                continue
            net=None
            begin=Q.stamp()
            if static:
                if key!="Free":
                    fn=numerical(key,bank,cal,labels,g)
            else:
                net=pilot.create(key,None)[0].to(device).eval()
                states=torch.load(src.with_suffix(".pt"),map_location=device,weights_only=True)
                net.load_state_dict(states[clock],strict=True)
                del states
                strips=[]
                def fn(z):
                    if z is inputs:
                        strip=torch.cat([net(t)[0]/40. for t in z.split(384)])
                        strips.append(strip[-len(x):])
                        return strip.index_select(1,g[3])
                    return network(net,z,g[3])
            fit=Q.stamp()-begin
            if key=="Free":
                preds={k:z[-len(x):]for k,z in Q.standalone(xx).items()}
                v=inputs.new_zeros(len(inputs),16)
                times={}
            else:
                v,preds,times=compute(fn,inputs,norm,scale,past,len(x),
                                      net if key in TWOSTAGE else None)
                intervene(fn,net,inputs[-len(x):],preds,times,key)
            times["load_or_fit"]=fit
            params=apply(cc,cal[1],xx,val[1],v[:n],v[n:],g,key,preds,times,inputs[n:],bench)
            policy.apply(key,inputs[n:],v[n:],val[1].index_select(1,g[3]),
                         phases,bench,preds,params,times)
            refdata=cost
            if not static:
                assert len(strips)==1
                refdata=(cost,strips.pop())
            save(stem,meta,preds,params,times,D.residency(slot%4),refdata)
            print("output",slot,i+1,key,clock,len(preds),round(time.time()-t0,1),flush=True)
            del net,v,preds,params
        except Exception:
            import traceback
            traceback.print_exc()
            faults.append((key,clock))
            torch.cuda.empty_cache()
    if faults:raise RuntimeError(faults)
    P.receipt(folder/"complete.json",dict(ref,start=t0,elapsed=time.time()-t0,cost=cost,partition=partition,
              names=list(names),n=n,m=len(val[0]),peak=torch.cuda.max_memory_allocated(),
              plans=plans(slot),gpu=D.residency(slot%4)))
