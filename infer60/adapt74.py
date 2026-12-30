"""Expose the frozen H53 network and AKR to actual paid addresses.

Retain the old Dense call bitwise. For other layouts, all 33 stations
still have both current timestamps. Match paid positions to the 24 Dense
slots in each of its eight views, then recompute the feature geometry.
No additional observations or new trained network parameters.
"""
from functools import lru_cache
import numpy as np,torch
from scipy.optimize import linear_sum_assignment
from reach53.frames import frames
from reach53.aperture import chart,CORE
from reach53.continuation import solve,WIDTHS
from .layout74 import array,OLD
from . import exterior70 as ex


def geometry(g,a):
    assert a in (1,2)
    rows=array(g)
    ref=rows[0]
    plan=rows[a]
    native=chart(ref)
    maps=[]
    for p in native:
        order=p.copy()
        for time in (-1,0):
            idx=np.flatnonzero((ref[:,2]==time)&(np.arange(75)>=27))
            ids=np.flatnonzero((plan[:,2]==time)&(np.arange(75)>=27))
            x=ref[p[idx],:2]
            y=plan[ids,:2]
            cost=((x[:,None]-y[None])**2).sum(-1)
            i,j=linear_sum_assignment(cost)
            order[idx[i]]=ids[j]
        assert np.array_equal(np.sort(order),np.arange(75))
        assert np.array_equal(plan[order,2],ref[:,2])
        maps.append(order)
    maps=np.stack(maps)
    pos=(plan[maps,:2]+.5)@frames().transpose(0,2,1)
    meta=np.concatenate((pos/16.,plan[maps,2:]/4.),-1)
    # Compute actual nearest-neighbor features in chart 0. The network
    # uses a single common derivative matrix for all views. For a
    # non-invariant geometry each chart needs its own matrix instead.
    ops=np.stack([operators(plan,p)for p in maps])
    return maps,meta,ops


def operators(plan,p):
    z=plan[p]
    xy=z[:,:2]
    r=np.linalg.norm(xy[:,None]-xy[None],axis=-1)
    dt=z[:,2,None]-z[None,:,2]
    use=np.ones(75,dtype=bool)
    use[[8,17,26]]=False
    mask=(dt==0)&(r>0)&use[None]
    near=np.argsort(np.where(mask,r,np.inf),axis=1,kind="stable")[:,:2]
    prev=np.argmin(np.where((r==0)&(dt!=0),abs(dt),np.inf),axis=1)
    b=np.arange(75)
    sp=[]
    for j in range(2):
        k=near[:,j]
        assert (r[b,k]>0).all()and (dt[b,k]==0).all()
        sp.append((np.eye(75)-np.eye(75)[k])*use[:,None]/r[b,k,None])
    assert np.all(dt[b,prev]!=0)and np.all(r[b,prev]==0)
    time=(np.eye(75)-np.eye(75)[prev])/dt[b,prev,None]
    base=np.stack([*sp,time]).reshape(-1,75).T
    cross=base[:,:150].reshape(75,2,75).transpose(1,0,2)
    grad=(base[:,150:][None]@cross).transpose(1,0,2)
    return np.concatenate((base,grad.reshape(75,150)),axis=1)


@lru_cache(None)
def adapted(g,a,device):
    maps,meta,ops=geometry(g,a)
    return (torch.tensor(maps,device=device),torch.tensor(meta,device=device,dtype=torch.float32),
            torch.tensor(ops,device=device,dtype=torch.float32))


def h53(anchor,v,g,a):
    if a==0:return ex.packets(anchor,v,g,OLD).double()
    assert anchor.name=="SelfScale"
    # Re-apply the frozen head with the adapted chart tensors. Values
    # remain in their original physical units after undoing normalization.
    from reach53.aperture_reader import normalize,scale
    order,pos,op=adapted(g,a,v.device)
    def work(q):
        unit=ex.safeunit(q)
        x,u=normalize(q/unit)
        val=x[:,order]
        h=torch.einsum("bvi,vij->bvj",val,op)
        raw,time,cross=h.split((150,75,150),-1)
        mag=scale(time[:,0])
        time=time/mag[:,None]
        cross=cross/mag[:,None]
        amp=scale(raw,.02)
        ratio=scale(cross,.02)/scale(time,.08)
        feat=torch.cat([val,time,raw/amp,cross/ratio],-1)
        ctx=torch.cat((pos.flatten(1)[None].expand(len(q),-1,-1),.5*amp.log(),.5*ratio.log(),
            scale(time).log()*.5,torch.cat([torch.zeros_like(mag),mag.log()*.25],1)[:,None].expand(-1,8,-1)),2)
        x=anchor.raw(feat)
        t=anchor.edge(time)
        state=anchor.even(torch.cat((x.square().log1p(),(x*t).asinh(),ctx),-1))
        for layer in (anchor.mid,anchor.end):x,state=layer(x,state,"NoProduct")
        estimates=anchor.back(anchor.direct(x)+anchor.route(t*(1.+state.tanh())))
        body=(estimates*anchor.back(anchor.logits(state)).softmax(1)).sum(1)
        dc=body.mean(1,True)
        y=dc+(body-dc)*ratio[:,0].clamp(.04,2.).sqrt()
        return y*(u*mag)*unit
    return torch.cat([work(q)for q in v.flatten(0,-2).split(2048)]).double().view(*v.shape[:-1],16)


@lru_cache(None)
def stencils(g,a,device):
    plan=array(g)[a]
    cells={tuple(row):i for i,row in enumerate(plan)}
    out=[]
    for t in (-1,0):
        points=[(i,cells[(x,y,t-1)],x,y)for (x,y,k),i in cells.items()if k==t and (x,y,t-1)in cells]
        i,j,x,y=np.asarray(points).T
        xy=np.stack((x,y),1)
        rec,loo,_,var=zip(*(solve(xy,np.asarray(CORE),r,.003)for r in WIDTHS))
        tensor=lambda z:torch.tensor(np.stack(z),device=device,dtype=torch.double)
        out.append((i.tolist(),j.tolist(),tensor(rec),tensor(loo)-torch.eye(len(i),device=device),tensor(var)))
    return out


def akr(v,g,a):
    ops=stencils(g,a,v.device)
    unit=ex.safeunit(v).double()
    z=(v/unit.to(v)).double()
    d=[z[...,i]-z[...,j]for i,j,*_ in ops]
    w=torch.cat(d,-1)
    norm=w.square().mean(-1,True).sqrt().clamp_min(1.e-14)
    score=0.
    for vec,(_,_,rec,loo,var) in zip(d,ops):
        res=torch.einsum("...m,lmn->...ln",vec/norm,loo)
        score=score+(res.square()/var+var.log()).sum(-1)
    prob=(-.5*vec.size(-1)*score/w.size(-1)).softmax(-1)
    out=(torch.einsum("...m,lmn->...ln",vec,rec)*prob[...,None]).sum(-2)
    return (out*unit).to(v).double()


def increments(v,g,a):
    i,j,*_=stencils(g,a,v.device)[-1]
    return v[...,i].double()-v[...,j].double()
