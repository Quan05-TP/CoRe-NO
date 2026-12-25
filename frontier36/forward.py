"""Frozen readings to predictions. No hidden labels are available here."""
import os,json,time
from pathlib import Path
import numpy as np
import torch
from relay35 import study,guard
from reach33 import innovation
from . import deploy as D,stream,decision as Q,risk,trust,prepare as P

ADJUST=("Full","Verify","Robust","Model","Identified")
NATURAL=("Native","Contrast","Replace")
DETAIL=("NoArrival","NoWave","NoFlow","NoCatalog","NoBands","NetOnly",
        "Reverse","NoAgreement","NoClock","NoMeta","Wide","Short","Conservative","Square")
EXPERIMENT=("Chart","ChartDirect","March")
AUDIT=("Early","Impute","Reflect")
TWOSTAGE=tuple(k for k in D.SELECT+D.ACTIVE if k!="ApertureDirect")
ORDER=("Ridge","Nystrom","FullAKR")
STANDALONE=("Envelope","Pulse","Edge","Atlas","Catalog","Motion","Arrival","ArrivalReverse")
STAT=("Posterior","Evidence")


def columns(name):
    if name=="Free":
        return STANDALONE+ADJUST+DETAIL
    if name in ORDER:return NATURAL+ADJUST
    assert name in D.MODELS,name
    return NATURAL+ADJUST+(DETAIL if name in EXPERIMENT else ())+(
        AUDIT if name in TWOSTAGE else ())


def plans(slot):
    keys=[]
    if slot==0:keys.append(("Free","static"))
    if slot<len(ORDER):keys.append((ORDER[slot],"static"))
    return keys+[(m,c)for m in D.roster(slot)for c in D.CLOCKS]


def target(root,slot,name,clock):
    return root/"out"/str(slot)/(name+"_"+clock)


def restore(stem,meta):
    value=json.loads(stem.with_suffix(".json").read_bytes())
    assert all(value[k]==v for k,v in meta.items())
    assert P.filehash(stem.with_suffix(".npz"))==value["digest"]
    return value


def save(stem,meta,preds,params,seconds,gpu,ref=None):
    names=columns(meta["model"])
    assert set(preds)==set(names) and set(params)==set(STAT)
    payload={k:preds[k].double().cpu().numpy()for k in names}
    payload.update({k:params[k].double().cpu().numpy()for k in STAT})
    rows=meta["records"]
    for k,v in payload.items():
        assert v.shape==(rows,dict(Posterior=19,Evidence=14).get(k,16)),(k,v.shape)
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
    assert v.shape==(len(x),16)and alt.shape==repl.shape==(rows,16)
    preds=dict(Native=v[-rows:],Contrast=alt,Replace=repl)
    if net is not None:
        begin=Q.stamp()
        values=list(zip(*(batch(net,t)for t in x[-rows:].split(384))))
        assert float(torch.stack(values[-1]).amax())<.0001
        for name,q in zip(AUDIT,values[:3]):
            preds[name]=torch.cat(q).index_select(1,net.core)/40.
        r["counterfactual"]=Q.stamp()-begin
    return v,preds,r


def apply(cc,truth,xx,check,p1,p2,geom,name,preds,times):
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
    params=dict(Posterior=stats[n:],Evidence=e)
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


def common(bank,cal,val,labels,device,tiny=False):
    begin=Q.stamp()
    prior=Q.priors(bank,device,tiny)
    memo=Q.likelihood(cal,labels)
    t1=Q.stamp()
    cc=Q.context(cal[0],prior,memo)
    t2=Q.stamp()
    xx=Q.context(val,prior,memo)
    end=Q.stamp()
    return cc,xx,dict(libraries=t1-begin,source=t2-t1,cases=end-t2)


@torch.no_grad()
def run(home,root,slot,code,bank,digest,readings):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    t0=time.time()
    device="cuda"
    path=home/"external36"/"readings.npy"
    assert P.filehash(path)==readings
    x=np.load(path,allow_pickle=False)
    assert x.shape==(D.RECORDS,75) and x.dtype==np.float32 and np.isfinite(x).all()
    cal,val,labels,names=stream.calibration(P.paths(root/"sources"))
    g=risk.geometry(device)
    inputs,norm,scale,past=data(x,cal,val,device)
    n=len(cal[0])
    print("predict",slot,inputs.shape,time.time(),flush=True)
    cc,xx,cost=common(bank,cal,val=inputs[n:],labels=labels,device=device)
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
                net=study.create(key,None)[0].to(device).eval()
                states=torch.load(src.with_suffix(".pt"),map_location=device,weights_only=True)
                net.load_state_dict(states[clock],strict=True)
                del states
                fn=lambda z:network(net,z,g[3])
            fit=Q.stamp()-begin
            if key=="Free":
                preds={k:z[-len(x):]for k,z in Q.standalone(xx).items()}
                v=inputs.new_zeros(len(inputs),16)
                times={}
            else:
                v,preds,times=compute(fn,inputs,norm,scale,past,len(x),
                                      net if key in TWOSTAGE else None)
            times["load_or_fit"]=fit
            params=apply(cc,cal[1],xx,val[1],v[:n],v[n:],g,key,preds,times)
            save(stem,meta,preds,params,times,D.residency(slot%4),cost)
            print("output",slot,i+1,key,clock,len(preds),round(time.time()-t0,1),flush=True)
            del net,v,preds,params
        except Exception:
            import traceback
            traceback.print_exc()
            faults.append((key,clock))
            torch.cuda.empty_cache()
    if faults:raise RuntimeError(faults)
    P.receipt(folder/"complete.json",dict(ref,start=t0,elapsed=time.time()-t0,cost=cost,
              names=list(names),n=n,m=len(val[0]),peak=torch.cuda.max_memory_allocated(),
              plans=plans(slot),gpu=D.residency(slot%4)))
