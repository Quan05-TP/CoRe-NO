"""Fit paired conditional covariance filters on simulated histories.

Every history has a constant and a fluctuation. A high static gradient
can dominate the levels while its contribution to the future change
is zero. Use two separate instruments. One contrasts the 20 static
sensor means. The second contrasts consecutive measurements at the
same site. The latter is insensitive to *any* static field. Each
instrument fits gauge-free joint models for all simulated families
at several quantiles of sampling rate and transverse smoothness.

Use clock and scale only as a prior on plausible laws. Always score
the resulting posterior response against held-out simulated outcomes
before deciding to act.
"""
import math
import torch
from inverse29.generators import grid
from . import risk


def sites(device):
    nodes=grid(risk.MODE)[:75]
    loc=sorted(set(tuple(t[:2])for t in nodes))
    assert len(loc)==20
    m=torch.zeros(75,20,device=device,dtype=torch.double)
    for j,g in enumerate(nodes):
        m[j,loc.index(tuple(g[:2]))]=1.
    u=m/m.sum(0,True)
    # Helmert contrasts of the station averages remove the one
    # unidentifiable global offset without singling out a reference.
    h=torch.eye(20,dtype=m.dtype,device=device)[:,1:]
    v=torch.arange(20,device=device)[:,None]<torch.arange(1,20,device=device)[None]
    basis=h-v/torch.arange(1,20,device=device,dtype=m.dtype)
    basis=basis/basis.square().sum(0,True).sqrt()
    return u@basis


def summaries(x,g):
    geo,centroid=g
    a,b=geo[2].unbind()
    values=x-x[:,:1]
    v=values-values.mean(1,True)
    level=v@centroid
    u=x.index_select(1,a)-x.index_select(1,b)
    tau=risk.rms(u)
    sigma=risk.rms(v)
    t=(tau/sigma).clamp(1.e-6,8.).log()
    # The ratios are properties of this exterior row only.
    _,_,_,f=shape(x,geo)
    return level/risk.rms(level),u/tau,t,f,tau


def shape(x,g):
    z=x.index_select(1,g[0]).reshape(-1,4,2,2,4)
    u=z[:,1:]-z[:,:-1]
    q=risk.corr(u[:,:,:,0].flatten(1),u[:,:,:,1].flatten(1))
    a=risk.corr(u[:,:-1].flatten(1),u[:,1:].flatten(1))
    b=risk.corr(u[:,:,:,:,:-1].flatten(1),u[:,:,:,:,1:].flatten(1))
    return q,a,b,.55*q+.45*b


def covariance(v):
    # Generator sign is not assumed known. Estimate an uncentered
    # second moment in the observation and response coordinates.
    return v.transpose(0,1)@v/len(v)


def group(a,x,y,geo,generators,classes=3):
    # For each source, separate slow from fast and laterally smooth
    # from rough. Reuse one parent covariance as a shrinkage target.
    v,u,t,coh,d=summaries(x,geo)
    s=risk.rms(y/d)
    r=y/d/(s/6.).clamp_min(1.)
    z=torch.cat([v,u,r],1)
    out=[]
    ranges=[]
    for j in range(generators):
        use=a==j
        count=int(use.sum())
        assert count>=4*classes
        parent=covariance(z[use])
        cut=torch.quantile(t[use].flatten(),torch.arange(1,classes,device=x.device,dtype=x.dtype)/classes)
        code=(t>cut).sum(1)
        for h in range(classes):
            pick=use&(code==h)
            if int(pick.sum())<32:pick=use
            below=coh[:,0]<=coh[pick,0].median()
            for keep in (below,~below):
                valid=pick&keep
                if int(valid.sum())<32:valid=pick
                m=180./(180.+int(valid.sum()))
                out.append((1.-m)*covariance(z[valid])+m*parent)
                ranges.append(torch.stack((t[valid].mean(),t[valid].std().clamp_min(.42),
                                             coh[valid].mean(),coh[valid].std().clamp_min(.21))))
    return torch.stack(out),torch.stack(ranges)


def factor(cov,kind,eta):
    # Eliminate unknown overall contrast by marginal likelihood.
    if kind=="Motion":cov=cov[:,19:,19:]
    m=cov.shape[1]-16
    hh=cov[:,:m,:m]
    hz=cov[:,:m,m:]
    zz=cov[:,m:,m:]
    diag=torch.eye(m,device=cov.device,dtype=cov.dtype)
    ch=torch.linalg.cholesky(hh+diag*eta)
    precision=torch.cholesky_inverse(ch)
    solve=precision@hz
    logdet=2.*ch.diagonal(dim1=1,dim2=2).log().sum(1)
    residue=zz-hz.transpose(1,2)@solve
    trace=residue.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-10)
    return precision,solve,logdet,trace


def fit(x,y,labels,classes=3):
    g=risk.geometry(x.device)
    if y.shape[1]==160:y=y.index_select(1,g[3])
    geo=(g,sites(x.device))
    n=int(labels.max())+1
    cov,stats=group(labels,x,y,geo,n,classes)
    models=[]
    for kind in ("Joint","Motion"):
        models.append(tuple(torch.cat(v,0)for v in zip(*(
           factor(cov,kind,eta)for eta in (.0015,.017,.092)))))
    return geo,stats.repeat(3,1),models,n


def forecast(z,w,stats,t,f,dim,temperature,variant):
    precision,solve,dets,trace=w
    k,m=precision.shape[:2]
    value=z@(precision.transpose(0,1).reshape(m,-1))
    value=value.view(len(z),k,m)
    cost=(value*z[:,None]).sum(-1).clamp_min(1.e-15)/m
    score=-.5*(dets+m*cost.log())
    if variant=="Marginal":score=score*0.
    mu,sigma,p,q=stats.T
    prior=-.5*((t-mu)/sigma).square()-sigma.log()
    if variant=="Texture":prior=prior-.5*((f-p)/q).square()-q.log()
    if variant=="Clockless":prior=0.*prior
    belief=(score*temperature+prior).softmax(1)
    v=(z@solve.transpose(0,1).reshape(m,-1)).view(len(z),k,16)
    pred=(belief.unsqueeze(1)@v)[:,0]
    # Quantify posterior disagreement and within-law variation separately.
    spread=(belief*(v-pred[:,None]).square().mean(-1)).sum(1,True)
    cond=(belief*cost*trace[None]*(m/(m-2.))).sum(1,True)
    n=dim
    mass=belief.view(len(z),3,n,-1).sum((1,3))
    evidence=torch.logsumexp(score*temperature+prior,1,True)-math.log(k)
    return pred,spread,cond,mass,evidence


def apply(x,bank,temperature=.4,variant="Paired"):
    geo,stats,models,n=bank
    v,u,t,f,d=summaries(x,geo)
    left=forecast(torch.cat((v,u),1),models[0],stats,t,f,n,temperature,variant)
    right=forecast(u,models[1],stats,t,f,n,temperature,variant)
    a,b=left[0],right[0]
    mix=(.5+.38*torch.tanh(.76*(t+1.55)))
    h=mix*a+(1.-mix)*b
    def diag(s):
        q,spread,within,mass,e=s
        return torch.cat([spread.sqrt(),within.sqrt(),mass.square().sum(1,True),e],1)
    state=torch.cat([diag(left),diag(right),risk.corr(a,b),risk.rms(h),mix],1)
    return h*d,a*d,b*d,state,left[3],right[3]


@torch.no_grad()
def predict(x,bank,batch=256,**kw):
    return tuple(torch.cat(a)for a in zip(*(apply(t,bank,**kw)for t in x.split(batch))))


def check():
    torch.set_num_threads(1)
    torch.manual_seed(360776)
    x=torch.randn(1024,75,dtype=torch.double)
    y=x[:,:16]
    g=torch.arange(len(x))//256
    bank=fit(x,y,g)
    p=predict(x[:47],bank)
    q=predict(x[:47]*.39+.87,bank,batch=27)
    for u,v in zip(p[:3],q[:3]):torch.testing.assert_close(u*.39,v)
    torch.testing.assert_close(p[3],q[3])
    assert (p[1]-y[:47]).square().mean()<.35
    for a in p[4:]:
        torch.testing.assert_close(a.sum(1),torch.ones(47,dtype=x.dtype))
    s=torch.zeros_like(x[:4])
    assert not predict(s,bank)[0].count_nonzero()
    print("covariance checks",len(x))
