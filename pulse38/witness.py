"""Predict hidden changes and check transfer on a strictly external reveal.

A prefix excludes the current eight nearest-edge readings. The suffix
scores their innovations *before* using them to update the hidden map.
All prediction laws are centered contrasts of one joint covariance.
The conditional likelihood under a flat log-amplitude prior is the
difference of two marginal log likelihoods of nested observation sets.
"""
import math
import torch
from frontier36 import risk
from . import families


def transform(device,kind="Level"):
    xyz=families.spacetime(device)[:75]
    x,y,t=xyz.T
    fresh=(t==0.)&(y.abs()==5.5)
    assert int(fresh.sum())==8
    I=torch.eye(75,device=device,dtype=torch.double)
    if kind=="Motion":
        a,b=risk.geometry(device)[2]
        rows=I[a]-I[b]
        fresh=fresh[a]
        z=torch.cat((rows[~fresh],rows[fresh]))
    elif kind=="Level":
        order=torch.cat((I[~fresh],I[fresh]))
        # Orthogonal coordinates for all contrasts of the prefix. For
        # each added site subtract only the mean of the original prefix.
        j=torch.arange(1,67,device=device)
        q=order[1:67]-order[:67].cumsum(dim=0)[:-1]/j[:,None]
        q=q/q.norm(dim=1,keepdim=True)
        z=torch.cat((q,order[67:]-order[:67].mean(0,True)))
    else:raise KeyError(kind)
    assert z.shape==(55 if kind=="Motion" else 74,75)
    torch.testing.assert_close(z.sum(1),z.new_zeros(len(z)))
    return z


def gaussian(cov):
    l=torch.linalg.cholesky(cov)
    ld=2.*l.diagonal(dim1=-2,dim2=-1).log().sum(1)
    return torch.cholesky_inverse(l),ld


def factor(q,ids,noise,kind="Level"):
    z=transform(q.device,kind)
    k=len(z)-8
    w=z@q[:,:75,:75]@z.T
    # Model additive sensor contamination in physical space. The
    # target is the signed increment of the noise-free field.
    w=w+(noise**2)*(z@z.T)
    P,d=gaussian(w)
    S,h=gaussian(w[:,:k,:k])
    lift=z@q[:,:75,75:]
    B=P@lift
    C=S@lift[:,:k]
    reveal=S@w[:,:k,k:]
    R=q[:,75:,75:]-lift.transpose(1,2)@B
    E=w[:,k:,k:]-w[:,k:,:k]@reveal
    var=R.diagonal(dim1=1,dim2=2).mean(1).clamp_min(0.)
    delta=E.diagonal(dim1=1,dim2=2).mean(1).clamp_min(0.)
    assert all(torch.isfinite(a).all() for a in (P,S,B,C,d,h,var,delta))
    return z,ids,P,S,d,h,B,C,reveal,var,delta


def prepare(n=384,m=224,device="cuda",noise=(.004,.043,.19),extra=None):
    cov,j=families.archive(n,m,device)
    if extra:
        v,t=extra
        cov=torch.cat([cov,v])
        j=torch.cat([j,t])
    result=[]
    for kind in ("Level","Motion"):
        # Stack noise levels into the library. Cost is a quadratic
        # feature product against a common bank of inverse operators.
        layers=[factor(cov,j,a,kind)for a in noise]
        z=layers[0][0]
        ids,P,S,d,h,B,C,M,var,delta=[torch.cat(t)for t in zip(*(l[1:]for l in layers))]
        def matrix(A):
            i,j=torch.triu_indices(A.shape[1],A.shape[2],device=device)
            return (A[:,i,j]*(1.+(i!=j))).T.contiguous(),i,j
        def bank(A):return A.transpose(0,1).flatten(1).contiguous()
        num=ids.bincount()
        logw=-num[ids].double().log()
        result.append((z,ids,matrix(P),matrix(S),d,h,bank(B),bank(C),bank(M),var,delta,logw))
    return result


def score(x,precision,ld):
    p,i,j=precision
    m=x.shape[1]
    power=(x.index_select(1,i)*x.index_select(1,j))@p
    power=power.clamp_min(1.e-20)
    return -.5*(ld+m*(power/m).log()),power/(m-2.)


def posterior(x,sample,alpha,beta):
    z,ids,f,p,d,h,B,C,M,var,delta,logw=sample
    # Only a shared scale is used. No reading under audit enters
    # either the prefix, its norm, or its posterior over laws.
    # Column 8 has t = -1 and so always belongs to the prefix.
    a=x-x[:,8:9]
    y=a@z.T
    pre=y[:,:-8]
    scale=risk.rms(pre)
    v=y/scale
    u=v[:,:-8]
    early,power=score(u,p,h)
    whole,revealed=score(v,f,d)
    first=(early*alpha+logw).softmax(1)
    last=(early*alpha+(whole-early)*beta+logw).softmax(1)
    def vectors(x,op):return (x@op).reshape(len(x),len(ids),-1)
    def mean(w,q):return (w[:,None,:]@q)[:,0]
    def memory(w,v,z,r):
        pred=mean(w,v)
        spread=(w*(v-pred[:,None]).square().mean(2)).sum(1,True)
        unexplained=(w*z*r).sum(1,True)
        return pred,spread,unexplained
    g,sm,um=memory(first,vectors(u,M),power,delta)
    s=mean(first,vectors(u,C))
    q,sw,uw=memory(last,vectors(v,B),revealed,var)
    no=mean(first,vectors(v,B))
    fresh=v[:,-8:]
    surprise=risk.rms(fresh-g)
    def concentration(a):return a.square().sum(1,True)
    mass=torch.stack([last[:,ids==j].sum(1)for j in ids.unique()],1)
    # All diagnostics in prefix-normalized units. A large posterior
    # concentration is not sufficient to establish low conditional risk.
    info=torch.cat((risk.rms(s),risk.rms(q),risk.rms(s-q),risk.rms(q-no),
            risk.rms(g),risk.rms(fresh),surprise,(sm+um).sqrt(),sw.sqrt(),
            uw.sqrt(),concentration(first),concentration(last),
            .5*(last-first).abs().sum(1,True),risk.corr(fresh,g),risk.corr(s,q),
            risk.corr(q,no),mass),1)
    return q*scale,s*scale,no*scale,g*scale,fresh*scale,info


def predict(x,bank,alpha=.30,beta=.62,batch=160):
    out=[]
    for sample in bank:
        parts=[posterior(row,sample,alpha,beta)for row in x.split(batch)]
        out.append(tuple(torch.cat(t)for t in zip(*parts)))
    return out


def check():
    torch.manual_seed(3828)
    torch.set_num_threads(1)
    x=torch.randn(17,75,dtype=torch.double)
    bank=prepare(n=8,m=64,device="cpu")
    a=predict(x,bank,batch=6)
    b=predict(x*-3.7+.72,bank)
    z=families.spacetime("cpu")[:75]
    hide=(z[:,1].abs()==5.5)&(z[:,2]==0.)
    change=x.clone()
    change[:,hide]=torch.randn(17,8,dtype=x.dtype)
    c=predict(change,bank)
    for i,(u,v,w)in enumerate(zip(a,b,c)):
        for j in range(5):
            torch.testing.assert_close(u[j]*-3.7,v[j])
        torch.testing.assert_close(u[5],v[5])
        for j in (1,3):
            torch.testing.assert_close(u[j],w[j],atol=1.e-10,rtol=1.e-10)
        assert (u[0]-w[0]).abs().max()>.01
        assert torch.isfinite(u[5]).all()
        torch.testing.assert_close(u[5][:,16:].sum(1),torch.ones(17,dtype=x.dtype))
        # Untempered scores reduce exactly to the full posterior.
        v=predict(x,bank,1.,1.)[i]
        m=bank[i]
        inputs=x@m[0].T
        priors=score(inputs,m[2],m[4])[0]+m[-1]
        mean=(priors.softmax(1)[:,None]@(inputs@m[6]).reshape(17,-1,16))[:,0]
        torch.testing.assert_close(v[0],mean)
    print("two clocks, masked innovations and disjoint signed scale checks pass")
