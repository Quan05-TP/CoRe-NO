"""Dynamic access using only a 67-value prefix and eight scalar queries."""
import numpy as np
import torch
from design43 import designs as D,screen as S,transport as T,controls as B
from design43 import reference as V
from . import protocol as P,records as R


def columns():
    p=np.unique(D.table())
    assert len(p)==16 and np.array_equal(p[:8],np.arange(8))
    return np.r_[np.arange(67),p+67]


def expand(a):
    assert a.shape[1]==P.WIDTH
    out=a.new_full((len(a),355),float("nan"))
    indices=torch.as_tensor(columns(),device=a.device,dtype=torch.long)
    out.index_copy_(1,indices,a)
    return out


def random_plans(n,seed,device):
    z=np.random.default_rng(seed*11+173).integers(0,4,n)
    return torch.as_tensor(z,device=device)


def endpoint(net,x,mode,uniform):
    key=net.kind
    b=x[:,:67]
    counter=T.Queries(x[:,67:])
    if key in P.ORDINARY:
        assert isinstance(net,V.Fixed)
        order=torch.arange(8,device=b.device)[None].expand(len(b),-1)
        t=D.ask4(counter.ask,order)
        y=net(torch.cat([b,t],1))
        return y,None,None,None,order,counter
    forced=None
    if key in P.FORCED:
        assert net.fixed==P.FORCED[key]
        forced=b.new_full((len(b),),net.fixed,dtype=torch.long)
    if mode in P.ARMS:forced=b.new_full((len(b),),int(mode),dtype=torch.long)
    if mode=="Slope":forced=B.threshold(b)
    if mode=="Uniform":forced=uniform
    j,v,r,d=D.access(net,b,counter.ask,mode,forced)
    pred,_,risk=net.estimate(b,v,j)
    return pred,j,risk,torch.cat([r,d],1),net.sensor.plan[j],counter


def sync(device):
    import time
    if torch.device(device).type=="cuda":torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def predict(net,x,seed,chunk=512):
    net.eval()
    device=x.device
    key=net.kind
    result=[]
    positions=[]
    odds=[]
    timings={}
    uniform=random_plans(len(x),seed,device)
    if key==P.PRIMARY:strength=net.strength
    for mode in P.columns(key):
        if key==P.PRIMARY:
            net.strength=0. if mode=="NoAdjust"else strength
            net.acquisition={"Known":"known","Within":"within"}.get(mode,"full")
            net.rule=mode if mode in P.SAME_PLAN else "Learned"
        out=[]
        idx=[]
        checked=[]
        risk=[]
        values=[]
        t=sync(device)
        for u,v in zip(x.split(chunk),uniform.split(chunk)):
            access="Learned"if mode in P.VARIANTS else mode
            y,j,f,r,order,tracker=endpoint(net,u,access,v)
            out.append(y)
            idx.append(order)
            checked.append(torch.stack(tracker.used,1))
            if key in P.JOINT:
                risk.append(f)
                if mode=="Learned":values.append(r)
                positions.append(j.to(torch.uint8))
        h=torch.cat(out)
        timings[mode]=sync(device)-t
        a=torch.cat(idx)
        assert torch.equal(a,torch.cat(checked))and a.shape==(len(x),8)
        assert (torch.diff(a.sort(-1).values,dim=1)>0).all()
        assert torch.isfinite(h).all()
        result.append(h)
        if key in P.JOINT:
            odds.append(torch.cat(risk))
            if mode=="Learned":value=torch.cat(values)
    data=dict(pred=torch.stack(result).cpu().numpy())
    if key in P.JOINT:
        data.update(layout=torch.cat(positions).view(len(odds),len(x)).cpu().numpy(),
                    confidence=torch.stack(odds).cpu().numpy(),value=value.cpu().numpy())
    if key==P.PRIMARY:
        net.rule,net.acquisition,net.strength="Learned","full",strength
    R.validate(data,key,len(x))
    return data,timings


def classical_data(bank):
    # Two independent simulator folds and two halves of every
    # supplementary family. Interleave the calibration strata too.
    n=62208
    assert bank.shape==(P.SOURCES,371)
    index=torch.arange(len(bank),device=bank.device)
    extra=index[2*n:].reshape(7,2,-1)
    def side(i):
        v=torch.cat([index[i*n:(i+1)*n],extra[:,i].reshape(-1)])
        generator=torch.Generator(device=bank.device).manual_seed(438715+i)
        return v[torch.randperm(len(v),device=v.device,generator=generator)]
    order=torch.cat([side(0),side(1)])
    assert torch.equal(order.sort().values,index)
    z=bank.index_select(0,order)
    old=torch.as_tensor(V.ordering(),device=z.device)
    return z.index_select(1,old),z[:,355:]


@torch.no_grad()
def classical(source,x,key):
    # Fixed set of 8 repeats. CenterAKR learns an exterior difference
    # scale as an alternative normalization of the FullAKR solver.
    counter=T.Queries(x[:,67:])
    ids=torch.arange(8,device=x.device)[None].expand(len(x),-1)
    v=D.ask4(counter.ask,ids)
    assert torch.equal(ids,counter.design())
    ix=torch.as_tensor(V.ordering(),device=x.device)
    z=torch.cat([x[:,:67],v],1).index_select(1,ix)
    a,b=source
    torch.manual_seed(437451)
    now=sync(x.device)
    if key=="CenterAKR":
        def unit(a):
            delta=a[:,:8]-a[:,8:16]
            rate=delta.square().mean(1,True).sqrt()
            h=a-a.mean(1,True)
            u=rate+.03*h.square().mean(1,True).sqrt()
            return torch.cat((h[:,:8]*1.5,h[:,8:]),1),u.clamp_min(1.e-14)
        a,scale=unit(a)
        b=b/scale*a.square().mean(1,True).sqrt()
        z,absorbed=unit(z)
        back=absorbed/z.square().mean(1,True).sqrt().clamp_min(1.e-14)
    fit=V.classical(a,b,"FullAKR" if key=="CenterAKR"else key)
    fit_time=sync(x.device)-now
    start=sync(x.device)
    pred=torch.cat([fit(t)for t in z.split(4096)])
    if key=="CenterAKR":pred=pred*back
    inference=sync(x.device)-start
    return dict(pred=pred[None].cpu().numpy()),dict(fit=fit_time,evaluate=inference)
