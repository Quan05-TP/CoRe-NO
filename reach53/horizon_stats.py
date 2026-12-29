"""Paired bootstrap for identical observations, decision value and full-risk constraints."""
from pathlib import Path
import sys
import numpy as np
import torch
from . import archive as ar
from .inference import design
from .horizon_reduce import (POLICIES,CHOICES,PICKS,READERS,SEAL,SPLIT,LOCK,
                              PANELS,UNITS,CLOCKS,N,NAMES,GAPS,SEEDS,rows,configure)
from .horizon_policy import POLICY,ORDERS
from .horizon_readers import ALL
from .evaluate import await_fit

DRAWS=10000
PRNG=7351391
FAMILIES={"Acoustic":(0,1),"Transport":(2,),"Convection":(3,4)}
CONTRAST={"Macro":np.asarray([1,1,2,1,1])/6.,
          "Distinct":np.asarray([1,1,2,0,2])/6.}
SOURCES=tuple(PANELS)+tuple(FAMILIES)+tuple(CONTRAST)
VIEWS=("decision","adaptive","constant")
SETS=("gap14","all","gap4","gap8")
PRIMARY=("file","row","initial")


def load(root,p,tick,seal=SEAL,policies=POLICIES):
    data=[]
    proof=[]
    for k in range(8):
        folder=root/tick/str(k)
        m=ar.get(folder/"unit.json")
        assert m["seal"]==seal
        data.append(ar.load(folder/(p+".npz"),m["cost"][p]))
        proof.append(m["cost"][p])
    a={k:np.stack([d[k]for d in data])for k in data[0]}
    for k in ("scale","row","unit","record","target"):
        assert (a[k]==a[k][:1]).all()
        a[k]=a[k][0]
    assert np.array_equal(a["reader"][:,:,:,0,0],a["policy"][:,:,:,0])
    assert np.array_equal(a["reader"][:,:,:,1,0],a["policy"][:,:,:,policies.index("Even")])
    return a,proof


def membership(x,p,mode,curation):
    if mode=="file" or p!="Thermal":return x["unit"]
    if mode=="row":return x["row"]
    assert mode=="initial"
    f=curation/(p+"Sources.json")
    assert ar.stamp(f)==ar.get(curation/"manifest.json")["panels"][p]["provenance"]
    labels=[v["info"]["initial"]for v in ar.get(f)]
    _,idx=np.unique(labels,return_inverse=True)
    return idx.reshape(-1)[x["record"]]


def group(x,ids):
    # Preserve seed and gap. Collapse windows within the resampling unit.
    z=np.moveaxis(x,2,0)
    out=np.zeros((int(max(ids))+1,)+z.shape[1:],dtype="d")
    np.add.at(out,ids,z)
    return np.moveaxis(out,0,1)


def collapse(x,ids,which):
    a=x["policy"] if which=="decision"else x["reader"][:,:,:,VIEWS.index(which)-1]
    n=int(ids.max()+1)
    y=np.zeros((n,2))
    np.add.at(y,ids,x["target"])
    aux=None
    if which=="decision":
        aux=group(x["freq"],ids),group(x["full"][:,:,:,:,0],ids)
    return group(a,ids),y,aux


def risk(plan,p,parts,gaps,device,block=1024,policies=POLICIES):
    # a [seed, unit, gap, method, norm]. Keep frequencies conditional on gap and seed.
    a,y,aux=parts
    assert np.all(y>=0.)and len(y)==plan.panels[p].shape[1]
    s,u,g,m,k=a.shape
    assert s==plan.count and g==3 and k==2
    tensor=lambda v:torch.as_tensor(np.ascontiguousarray(v,dtype="d"),device=device)
    num=tensor(a[:,:,gaps].mean(2).reshape(s*u,m*k))
    den=tensor(y)
    if aux is not None:
        freq,raw=aux
        f=tensor(freq[:,:,gaps].transpose(1,0,2,3)).reshape(u,-1)
        r=tensor(raw[:,:,gaps].transpose(1,0,2,3,4)).reshape(u,-1)
    z=[]
    for start in range(0,len(plan.seeds),block):
        sl=slice(start,start+block)
        x=tensor(plan.seeds[sl])/s
        b=tensor(plan.panels[p][sl])
        h=len(x)
        joint=(x[:,:,None]*b[:,None]).reshape(h,-1)
        loss=(joint@num).reshape(h,m,k)
        if aux is not None:
            weights=(b@f).reshape(h,s,len(gaps),N)
            weights=weights/weights.sum(3,True)
            summed=(b@r).reshape(h,s,len(gaps),N,2)
            matched=(weights[...,None]*summed).sum(3).mean(2)
            loss[:,policies.index("Matched")]=(x[:,:,None]*matched).sum(1)
        z.append(loss/(b@den)[:,None])
    z=torch.cat(z).cpu().numpy()
    assert np.isfinite(z).all()
    truth=a[:,:,gaps].mean(2).sum(1)/y.sum(0)
    np.testing.assert_allclose(z[1:9],truth,rtol=2.e-11,atol=2.e-12)
    np.testing.assert_allclose(z[0],truth.mean(0),rtol=2.e-11,atol=2.e-12)
    return z


def comparison(which,policies=POLICIES,actions=POLICY,readers=READERS,trainable=ALL):
    if which=="decision":
        allref=policies[1:-1]
        scores={"Envelope":allref,"Learned":actions[1:],"Constants":NAMES,
                "Posterior":rule_names_for_tests()}
        orders=policies
    else:
        orders=readers
        scores={"Envelope":readers[1:],"Learned":trainable[1:],"Standard":("DeepONet","Senseiver",
                "Position","SHRED","AKR","TraceJ0","LawMean","Adaptive")}
    scores.update({k:(k,)for k in orders[1:]})
    return orders,scores


def rule_names_for_tests():return CHOICES[len(ORDERS):]


def combined(a,families=FAMILIES,contrast=CONTRAST):
    assert contrast and all(np.shape(w)==(a.shape[0],) for w in contrast.values())
    terms=[a]
    for group in families.values():terms.append(a[list(group)].mean(0,keepdims=True))
    for w in contrast.values():
        terms.append((w.reshape((-1,)+(1,)*(a.ndim-1))*a).sum(0,keepdims=True))
    return np.concatenate(terms)


def interval(a):
    assert np.isfinite(a).all()
    return np.quantile(a[:,9:],[.025,.975],axis=1)


def summary(x,which,compare=comparison,panels=PANELS,families=FAMILIES,contrast=CONTRAST):
    # Strongest control selected independently per panel, metric, seed and bootstrap.
    names,ref=compare(which)
    primary=combined(x[:,:,0],families,contrast)
    for label,group in ref.items():
        ids=[names.index(k)for k in group]
        y=np.take(x,ids,axis=2)
        b=combined(y.min(2),families,contrast)
        ids=np.argmin(y[:,0],axis=1)
        assert (b>0).all()
        gain=100.*(1.-primary[:,:,0]/b[:,:,0])
        ratio=primary[:,:,1]/b[:,:,1]
        lo,hi=interval(gain)
        inf,sup=interval(ratio)
        wins=(gain[:,1:9]>0).sum(1)
        for j,p in enumerate(tuple(panels)+tuple(families)+tuple(contrast)):
            cells=[j]if j<len(panels)else families[p]if p in families else np.flatnonzero(contrast[p])
            winner=lambda k:"|".join(group[ids[i,k]]for i in cells)
            a=primary[j,0]
            yield dict(panel=p,method=names[0],reference=label,best=winner(0),full_best=winner(1),
                       spatial=a[0],alternative=b[j,0,0],gain_pc=gain[j,0],lo_pc=lo[j],hi_pc=hi[j],
                       wins=int(wins[j]),full=a[1],other_full=b[j,0,1],ratio=ratio[j,0],
                       lo_full=inf[j],hi_full=sup[j],passed=bool(lo[j]>0 and wins[j]>=6 and sup[j]<=1.01))


def scores(x,which,compare=comparison,panels=PANELS,families=FAMILIES,contrast=CONTRAST):
    names=compare(which)[0]
    n=len(names)-(which=="decision")
    for p,a in zip(tuple(panels)+tuple(families)+tuple(contrast),combined(x[:,:9],families,contrast)):
        for j,name in enumerate(names):
            yield dict(panel=p,method=name,rank=None if j>=n else 1+int((a[0,:n,0]<a[0,j,0]).sum()),
                       spatial=a[0,j,0],full=a[0,j,1],
                       **{"seed"+str(k):a[k+1,j,0]for k in range(8)})


def run(dest,slot,root,curation,*,seal=SEAL,split=SPLIT,compare=comparison,panels=PANELS,
        families=FAMILIES,contrast=CONTRAST,seed=PRNG,modes=PRIMARY,units=UNITS,policies=POLICIES):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    assert ar.stamp(curation/"manifest.json")==split
    for i in range(8):await_fit(root/f"lane{i}.log",i,timeout=4500)
    tick=CLOCKS[slot//4]
    tag=SETS[slot%4]
    gaps=[GAPS.index(int(tag[3:]))]if tag!="all"else list(range(3))
    x={}
    proof={}
    for p in panels:x[p],proof[p]=load(root,p,tick,seal,policies)
    main=[]
    contrasts=[]
    for mode in modes if tag in ("gap14","all")else ("file",):
        ids={p:membership(x[p],p,mode,curation)for p in panels}
        sizes={p:int(max(k)+1)for p,k in ids.items()}
        if mode=="file":assert tuple(sizes.values())==units
        plan=design(DRAWS,seed,count=8,sizes=sizes)
        for which in VIEWS:
            data=np.stack([risk(plan,p,collapse(x[p],ids[p],which),gaps,"cuda",policies=policies)for p in panels])
            meta=dict(tick=tick,subset=tag,view=which)
            if mode=="file":
                main.extend(dict(**meta,**r)for r in scores(data,which,compare,panels,families,contrast))
            line=list(summary(data,which,compare,panels,families,contrast))
            if mode!="file":line=[r for r in line if r["reference"]in ("Matched","Envelope","Learned","Constants")]
            contrasts.extend(dict(**meta,cluster=mode,**r)for r in line)
            a=next(r for r in line if r["panel"]=="Macro"and r["reference"]=="Envelope")
            print(tick,tag,mode,which,round(a["gain_pc"],5),a["wins"],flush=True)
    folder=dest/str(slot)
    rows(folder/"scores.csv",main)
    rows(folder/"comparisons.csv",contrasts)
    ar.put(folder/"ledger.json",dict(seal=seal,slots=proof,clock=tick,tag=tag,draws=DRAWS,seed=seed,
                                    scores=ar.stamp(folder/"scores.csv"),comparisons=ar.stamp(folder/"comparisons.csv")))
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
