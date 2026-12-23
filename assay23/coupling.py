"""Probe response-gradient sharing at fixed predictions, errors and features.

Only the readout tangent is changed. The gradients are population means,
not averages of per-row cosine scores. The tangent uses central vector RMSE
in the same units and with the same example weights as primary training.
"""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
from observatory.h22 import supply, reveals, bank, screen
from observatory.h15 import fit as F
from observatory.h15.source import norm,rms
from . import dual as D, historical as H

TANGENTS=("common","same","probability","dual","full","unaligned","weak","sign")


def gradient(m,x,y):
    z,s=norm(x)
    # g is the derivative with respect to the 500 unrestricted output
    # coefficients, in the 12 oriented frames, before assembly.
    with torch.no_grad():
        result,(info,p,a,w,l,b,h),rate=m.branches(z)
        h0=m.basis(h)
        common=D.balance.lift(h,b.reshape(len(x),2,2).square().sum(-1).sqrt())
        weight=2.*m.gain.sigmoid()*(m.h/(16*h0.shape[-1])*16.)**.5
    with torch.enable_grad():
        v=z.new_zeros((len(x),12,500),requires_grad=True)
        field=result+rate*D.T.deorient(v,m.order,m.sign,w)
        err=reveals.joint_error(field[:,m.central],y/s,rms(z[:,:8]-z[:,8:16]))
        g=torch.autograd.grad(err,v)[0].detach().index_select(2,m.central)
    # As a special case, if all other parameters are frozen this is the
    # exact loss gradient at a zero bias-free correction layer.
    m0=m.confusion
    raw=(m.diag.trace()).rsqrt()
    def transform(t):
        return t/((t.T@m.diag@t).trace().sqrt())
    weak=p@transform(D.factor(m0,.33))
    spec=m.metric
    ix=torch.randperm(16,generator=torch.Generator().manual_seed(2293))
    wrong=p@transform(spec[ix][:,ix])
    # With rank-one equal axis the parameter count is functionally
    # reduced, not a same-capacity base. It is used as a path diagnostic.
    equal=torch.ones_like(a)*.25
    def local(t):return D.balance.lift(h0,t)*weight
    def aggregate(v):return g.flatten(0,1).T@v.flatten(0,1)
    shared=aggregate(common)
    channel=[shared,aggregate(local(equal)),aggregate(local(p*raw)),aggregate(local(a)),
             aggregate(torch.cat([common,local(a)],-1)),aggregate(local(wrong)),
             aggregate(local(weak)),aggregate(local(a.sign()*.25))]
    return dict(zip(TANGENTS,channel))


def reference(m,x,y):
    z,s=norm(x)
    err=reveals.joint_error(m(z),y/s,rms(z[:,:8]-z[:,8:16]))
    return torch.autograd.grad(err,m.out.weight)[0].index_select(0,m.central)


def statistics(train,test):
    x=torch.stack(train).double().flatten(1)
    y=torch.stack(test).double().flatten(1)
    s=(x@x.T).diagonal().sqrt()
    t=(y@y.T).diagonal().sqrt()
    d=x@y.T
    u=d/(s[:,None]*t[None,:]).clamp_min(1.e-12)
    return dict(dot=d.tolist(),angle=u.tolist(),train=s.tolist(),validation=t.tolist())


def probe(m,d):
    m.eval()
    x=[gradient(m,u[-384:],v[-384:])for u,v in d["fit"]]
    y=[gradient(m,u,v)for u,v in d["dev"]]
    # Re-check an actual weight gradient on one train fold.
    a,b=d["fit"][7]
    torch.testing.assert_close(x[7]["full"],reference(m,a[-384:],b[-384:]),atol=3.e-7,rtol=.0008)
    tab={key:statistics([a[key]for a in x],[a[key]for a in y])for key in TANGENTS}
    m.train()
    return tab


def run(sim,cross,mode,out,seed=929419,steps=2304,b=128):
    torch.set_num_threads(1)
    F.seedall(seed)
    d=H.compact(sim,cross,mode)
    model=D.Dual(mode,d)
    tic=time.monotonic()
    (z,y,_),counts=F.bundle(supply.rows(d),seed,"DualFrame")
    opt=torch.optim.AdamW(model.parameters(),lr=.00165,weight_decay=.001)
    gen=torch.Generator().manual_seed(491+seed)
    report=dict(seed=seed,mode=mode,fit=counts,order=list(supply.SOURCES),batch=b,
                metric=model.metric.tolist(),confusion=model.confusion.tolist(),
                posterior=model.diag.tolist(),snapshots={})
    for i in range(steps+1):
        if i>0:
            ids=supply.draw(counts,b,gen,6)
            opt.zero_grad(set_to_none=True)
            cost=D.loss(model,z.index_select(0,ids),y.index_select(0,ids),10*b//16)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            lr=.00021+.00144*(.5+.5*np.cos(np.pi*max(0.,(i-512)/max(1,steps-512))))
            for group in opt.param_groups:group["lr"]=lr
            opt.step()
        if i in (0,256,1024,steps):
            table=probe(model,d)
            report["snapshots"][str(i)]=table
            print(mode,i,round(time.monotonic()-tic,3),flush=True)
            for k in TANGENTS:
                A=np.asarray(table[k]['angle'])
                off=A[~np.eye(16,dtype=bool)]
                print(k,*np.round([np.mean(A.diagonal()),np.mean(off),np.minimum(off,0.).mean(),
                                np.maximum(off,0.).mean()],5),flush=True)
    with out.open('x')as fp:fp.write(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),*map(int,sys.argv[5:]))
