"""Intervene on the final eight readings with frozen weights and compute."""
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from relay35 import source as S,replay as R
from aperture32 import gaussian as G
from . import risk_pilot as P
from .diagnose import auc


@torch.no_grad()
def replacements(net,x):
    assert not net.enc.full
    if net.kind.startswith("Branch"):
        h,obs,sign,t=net.features(x)
        _,mean,_,_,_,_=net.joint(h)
    else:
        out=net.parameters_before_reveal(x)
        mean,sign,t,obs=out[1],out[7],out[8],out[9]
    use=net.enc.probe[0]
    ref=net.enc.ref[0]
    # Express four estimates of the final inner-edge readings in
    # physical order and units. The targets do not enter this method.
    idx=torch.argsort(torch.searchsorted(torch.sort(use).values,net.enc.probe.contiguous()),dim=-1)
    def real(v):
        order=v.gather(2,idx[None].expand(len(x),-1,-1))
        order=(order*sign).sum(1)/sign.square().sum(1).clamp_min(.5)
        return order.index_select(1,torch.searchsorted(torch.sort(use).values,use.contiguous()))*t
    past=x.index_select(1,ref)
    delta=real(obs)
    observed=x.index_select(1,use)
    torch.testing.assert_close(past+delta,observed,atol=1.e-5,rtol=2.e-5)
    impute=past+real(mean)
    values=(x,x.index_copy(1,use,impute),x.index_copy(1,use,past),
            x.index_copy(1,use,2.*impute-observed))
    forecasts=[]
    for j,m in enumerate(values):
        y,q=net(m)
        if j==0:prior=q[1]
        else:torch.testing.assert_close(q[1],prior,atol=3.e-5,rtol=2.e-5)
        forecasts.append(y.index_select(1,net.core)/40.)
    amount=G.rms((observed-impute).cpu().numpy())/t[:,0].clamp_min(1.e-10).cpu().numpy()
    return torch.stack(forecasts,1).cpu().numpy(),amount


def run(args,c30,dest,models,seed=3509681):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        groups=list(R.released(args,c30))
        names,j,u,v,g=P.settings(args,"Check",96)
        groups.extend(("S"+name,u[j==i],v[j==i])for i,name in enumerate(names))
        x=torch.as_tensor(np.concatenate([a for k,a,b in groups]))
        y=np.concatenate([b for k,a,b in groups])[:,S.D.I.CORE].astype(float)
        ptr=np.cumsum([0]+[len(a)for k,a,b in groups])
        rows=[]
        for model in models:
            folder="branch" if model.startswith("Branch")else "chart" if model.startswith("Chart")else "flight" if model.startswith("Flight")else "aperture"
            for clock,net in R.load(args[0]/folder,model,seed):
                scores,mag=[np.concatenate(z)for z in zip(*(replacements(net,t)for t in x.split(256)))]
                assert np.isfinite(scores).all()
                for i,(name,_,__)in enumerate(groups):
                    z=slice(ptr[i],ptr[i+1])
                    den=G.rms(y[z]).mean()
                    err=np.sqrt(np.square(scores[z]-y[z,None]).mean(-1))
                    w=err[:,0]<err[:,1]
                    s=100.*(1.-err.mean(0)/den)
                    motion=G.rms(scores[z,0]-scores[z,1])
                    rows.append(dict(model=model,clock=clock,panel=name,n=len(w),
                         seen=s[0],impute=s[1],last=s[2],reverse=s[3],
                         value=s[0]-s[1],win=w.mean(),amount=motion.mean()/den,
                         surprise=auc(w,mag[z]),amplitude=auc(w,motion)))
                print(model,clock,*[round(r["value"],2)for r in rows[-len(groups):][:15]],flush=True)
            G.save(dest,rows)
