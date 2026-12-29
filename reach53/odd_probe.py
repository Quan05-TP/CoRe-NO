"""Exchange one even-time value for one adaptive odd-time observation.

The CUT arrays were already used in model development. Never use unpurchased
values to choose a location. Only the final evaluator has access to the target.
"""
from pathlib import Path
import sys
import torch
import numpy as np
from .geometry import PRIMARY, CORE
from .quadrature import invert, turn
from .compass_dev import PANELS, REF
from .archive import load, get, stamp
from .cut_plan import read, SITES
from .metrics import decompose, align, loss
from .span_score import rows

SCHEDULES=PRIMARY[1::2]


def observe74(even):
    assert even.shape[1:]==(3,25)
    # Omit the t=-4 reading at the last, asymmetric station.
    return even.flatten(1)[:,torch.arange(75,device=even.device)!=24]


def issue(paid,l):
    """Return a site, its two readings and the two interior hypotheses."""
    assert paid.shape[1]==74 and l.step==2 and l.frames==3
    n=len(paid)
    p=torch.as_tensor(l.xy()+.5,device=paid.device,dtype=paid.dtype)
    q=torch.tensor(CORE,device=paid.device,dtype=paid.dtype)+.5
    # 24 fully observed histories, plus frames -2 and 0 at site 25.
    x=torch.cat((paid[:,:24],torch.zeros_like(paid[:,:1]),paid[:,24:]),1)
    x=x.reshape(n,3,25)
    mask=torch.ones_like(x[:,0])
    mask[:,24]=0.
    xc=x[:,1:].mean((1,2),keepdim=True)
    scale=(x[:,1:]-xc).square().mean((1,2),keepdim=True).clamp_min(1.e-28).sqrt()
    y,r=invert((x-xc)/scale,mask,p[None].expand(n,-1,-1),mask[:,0]*2.,q)
    angle=r["rate"]@p.T-.5*r["phase"][:,None]
    # The other alias differs by exactly pi at time -1.
    u=turn(r["center"][:,None,:],angle)[...,0]
    query=u.abs().argmax(1)
    branch=torch.stack((u,-u),1)+r["offset"][:,None,None]
    return dict(site=query,price=74,branch=branch*scale+xc,
                paths=y[:,:,0]*scale,align=r["align"],residual=r["residual"])


def paid_value(mid,index):
    assert mid.ndim==2 and mid.shape==(len(index),25) and index.ndim==1
    return mid.gather(1,index[:,None]).squeeze(1)


def resolve(order,index,scalar):
    b=order["branch"]
    y=order["paths"]
    assert scalar.shape==index.shape==(len(y),)
    ix=torch.arange(len(y),device=index.device)
    residual=(b[ix,:,index]-scalar[:,None]).abs()
    decision=residual.argmin(1)
    return y[ix,decision],decision


def retrieve(x,l):
    """Evaluate mutually exclusive policies. Return no extra truth variables."""
    assert x.ndim==3 and x.shape[1:]==(5,25)
    even=x[:,::2]
    order=issue(observe74(even),l)
    q=order["site"]
    y=order["paths"]
    output={"Fold74":y[:,0],"Second74":y[:,1],"Mean74":y.mean(1)}
    chosen={}
    for k,index in (("OddMax",q),("OddFixed",torch.full_like(q,24))):
        scalar=paid_value(x[:,3],index)
        output[k],chosen[k]=resolve(order,index,scalar)
    p=torch.as_tensor(l.xy()+.5,device=x.device,dtype=x.dtype)
    c=torch.tensor(CORE,device=x.device,dtype=x.dtype)+.5
    n=len(x)
    for name,v,s in (("Mid75",x[:,2:],1.),("Past75",even,2.)):
        avg=v.mean((1,2),keepdim=True)
        scale=(v-avg).square().mean((1,2),keepdim=True).clamp_min(1.e-28).sqrt()
        a,_=invert((v-avg)/scale,torch.ones_like(v[:,0]),p[None].expand(n,-1,-1),
                   torch.full_like(v[:,0,0],s),c)
        output[name]=a[:,0,0]*scale[:,0]
    return {k:v.cpu().numpy() for k,v in output.items()},chosen,order


def compare(y,values,chosen,order):
    """Metrics from different counterfactual deployments on the same inputs."""
    n=len(y)
    errors={k:loss(v-y)[:,0] for k,v in values.items()}
    target=loss(y)[:,0]
    radius=(order["branch"][:,0]-order["branch"][:,1]).abs().cpu().numpy()*.5
    rows=[]
    for name,v in values.items():
        st=align(decompose(y,v).sum(0))
        rows.append(dict(method=name,windows=n,spatial=st["risk"][3],full=st["risk"][4],
                         cosine=st["cosine"][3],amplitude=st["amplitude"][3],
                         spatial_sse_gain=st["reduction"][3],oracle_sse_gain=st["corrected"][3]))
    info=dict(windows=n,fold_correct=float((errors["Fold74"]<errors["Second74"]).mean()),
              oracle_risk=np.minimum(errors["Fold74"],errors["Second74"]).sum()/target.sum(),
              halfgap_ratio=radius.max(1).mean()/max(1.e-25,radius[:,-1].mean()),
              alignment=order["align"].mean().item(),residual=order["residual"].mean().item())
    # Ties get half credit. The oracle can see the interior answer.
    for name,decision in chosen.items():
        d=decision.cpu().numpy()
        other=np.where(d==0,errors["Second74"],errors["Fold74"])
        info[name+"_high"]=float(d.mean())
        info[name+"_better"]=float(((errors[name]<other)+.5*(errors[name]==other)).mean())
        info[name+"_regret"]=errors[name].sum()/target.sum()-info["oracle_risk"]
    return rows,info


def evaluate(data,out):
    assert stamp(data/"manifest.json")==REF
    entries=[]
    branches=[]
    for p in PANELS:
        public=read(data,p)
        dt=np.diff(public["t"],axis=1)
        assert np.allclose(dt,dt[:,:1],atol=1.e-10,rtol=0.)
        h=get(data/"manifest.json")[p]["targets"]
        truth=load(data/(p+"Answer.npz"),h)["target"].astype("d")
        for l in SCHEDULES:
            idx=[SITES.index(tuple(q))for q in l.xy()]
            raw=torch.tensor(public["x"][:,:,idx],dtype=torch.double)
            for scale in [0]+list(np.unique(public["scale"])):
                mask=(public["scale"]==scale)|(scale==0)
                values,act,order=retrieve(raw[mask],l)
                metrics,log=compare(truth[mask],values,act,order)
                case=dict(panel=p,gap=l.gap,spacing=l.spacing,pitch=scale)
                entries.extend([dict(**case,**m)for m in metrics])
                branches.append(dict(**case,**log))
    out.mkdir(exist_ok=True,parents=True)
    rows(out/"analytic.csv",entries)
    rows(out/"choice.csv",branches)


if __name__=="__main__":evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
