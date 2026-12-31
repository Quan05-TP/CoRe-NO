"""External short increment differences at the designated minimum gap.

Use the same eight symmetry-related gaps along the measured square.
Reject all stations closer than g to either endpoint of the difference.
Remove the asymmetric landmark. This shapes the probes to the spatial
contrast task without requiring an auxiliary reading.
"""
from functools import lru_cache
import numpy as np,torch
from . import triple80 as tr,polar82 as po,flow80 as fl,layout74 as l,cov79 as cv
from .passage import difference
from .design80 import rms,ctr

D=torch.double
EPS=1.e-60


@lru_cache(None)
def layout(g,device):
    pos=cv.offsets(g)[0][:33]+.5
    sides=np.stack((np.arange(9,17),np.arange(25,33)),-1)
    d=np.linalg.norm(pos[:,None]-pos[None],axis=-1)
    assert np.allclose(d[sides[:,0],sides[:,1]],2. if g==14 else 1.)
    keep=np.stack([np.flatnonzero((np.minimum(d[i],d[j])>=g-1.e-7)&(np.arange(33)!=8))
                   for i,j in sides])
    assert (keep[:,:6]<8).all()and (keep[:,6:]>8).all()
    tensor=lambda x:torch.as_tensor(x,device=device)
    A=np.eye(33)[keep].transpose(0,2,1)@difference(keep.shape[1]).T
    L=np.eye(9)[keep[:,:6]].transpose(0,2,1)@difference(6).T
    T=np.eye(33)[sides].transpose(0,2,1)@difference(2).T
    return tensor(A),tensor(L),tensor(T),tensor(keep),tensor(sides)


def indices(A,L,channels,cols):
    sizes=(A.size(-1),A.size(-1),5)
    eye=A.new_zeros(A.size(0),sum(cols),sum(sizes[:channels]))
    offsets=np.cumsum([0]+list(cols))
    steps=np.cumsum([0]+list(sizes))
    for i,u in enumerate((A,A,L)[:channels]):
        eye[:,offsets[i]:offsets[i+1],steps[i]:steps[i+1]]=u
    return eye,sizes[:channels]


def sides(q,g,cov,noise,amplitude):
    # cov is [sample,mode,d,d]. Coordinates are [m,d,(lag)] in that order.
    n=cov.size(-1)
    channels=3 if n==75 else 2
    assert n in (66,75)
    A,L,T,kept,dropped=layout(g,q.device)
    grid,sizes=indices(A,L,channels,[33,33,9][:channels])
    observed=grid.transpose(-1,-2)@cov.unsqueeze(2)@grid
    coupling=T.transpose(-1,-2)@cov[:,:,None,33:66,:]@grid
    diag=torch.cat([a[...,None].expand(-1,b)for a,b in zip(noise.unbind(-1),sizes)],-1)
    tmp=diag[:,None,:]+noise.new_tensor([0.,.002])[:,None]
    K=observed[:,:,:,None]+torch.diag_embed(tmp[:,None,None])
    L0,ok=torch.linalg.cholesky_ex(fl.plus(K))
    assert torch.all(ok==0)
    rhs=coupling.transpose(-1,-2).unsqueeze(-3).expand(*K.shape[:-1],1)
    coef=torch.cholesky_solve(rhs,L0)
    # Recenter on the retained sites, including for unit conversion.
    # Channel centering before this step could leak via roundoff.
    v=tr.n.keys(g,q.device)
    low,high=q[...,v[-2]].double(),q[...,v[-1]].double()
    middle=(low+high)*.5
    inc=high-low
    acc=high[...,:9]-2.*low[...,:9]+q[...,:9].double()
    current=[ctr(middle[...,kept]),ctr(inc[...,kept]),ctr(acc[...,kept[:,:6]])][:channels]
    size=torch.stack([rms(v)for v in current],-1)
    use=amplitude[:,None,None,:].expand_as(size)
    scales=torch.stack([use,size,(size/use).clamp(.33,3.).sqrt()*use],-2)
    def basis(v):
        return torch.as_tensor(difference(v.size(-1)).T,dtype=D,device=q.device)
    inp=torch.cat([(v@basis(v)).unsqueeze(-2)/scales[...,i:i+1]
                   for i,v in enumerate(current)],-1)
    y=torch.einsum("btfsj,bmfljk->btfmslk",inp,coef)*scales[...,None,:,1,None,None]
    actual=inc[...,dropped]@basis(inc[...,dropped])
    rel=rms(y-actual[...,None,None,None,:])
    den=rms(actual)
    errors=rel/den.clamp_min(EPS)[...,None,None,None]
    return y,actual,errors,size[...,1]


def trial(h,q,g):
    pt=po.library(g,h.device)
    mid,d,ps=pt.start(h)
    fit=pt.learn(mid,d,ps.mean(1),12)
    p,nug,size=fit
    tag=p.new_tensor([[1.,1.,1.,1.],[1.,1.,1.,0.],[1.,1.,1.,-1.],[1.,1.,0.,0.]])
    X,Y,Z=pt.form(p.unsqueeze(-3)*tag[...,None],False)
    X,Y,Z=(u[...,:33,:33]for u in (X,Y,Z))
    cov=torch.cat((torch.cat((X,Z.transpose(-1,-2)),-1),torch.cat((Z,Y),-1)),-2)
    y1,response,_,scale=sides(q,g,cov,nug,size)
    generator=tr.bank(g,h.device)
    z=generator.learn(tr.channel(h,g),24)
    m,noise,units=z
    mask=generator.mask
    I=torch.ones_like(mask)
    real=torch.stack([I,I,I,mask])
    imag=torch.stack([I,I*0.,-I,I*0.])
    sp=torch.complex(m[...,None,:,:,:].real*real[:,None],m[...,None,:,:,:].imag*imag[:,None])
    cov=generator.cov(sp,False)
    block=cov.index_select(-2,generator.idx).index_select(-1,generator.idx)
    unit=torch.cat(units,-1).squeeze(1)
    y0,response2,_,_=sides(q,g,block,noise,unit)
    torch.testing.assert_close(response,response2)
    y=torch.cat((y0.flatten(4,5),y1.flatten(4,5)),4)
    return y,response,scale


def check(h,q,g):
    y,response,a=trial(h,q,g)
    res=rms(y-response[...,None,None,:])
    loss=res.sum(2)/rms(response).sum(2)[...,None,None].clamp_min(EPS)
    raw=rms(y).sum(2)/rms(response).sum(2)[...,None,None].clamp_min(EPS)
    # Positive evidence of direction against the separate channel,
    # and positive evidence against the reversed model.
    gain=(res[:,:,:,3:4]-res)
    effect=rms(y-y[:,:,:,3:4])
    amount=(gain.sum(2)/effect.sum(2).clamp_min(EPS)).clamp(-1.,1.)
    base=rms(response)
    total=base.sum(2)
    ratio=total/a.sum(2).clamp_min(EPS)
    risk=(loss.amin(-1)-1.).clamp(-1.,1.)
    return loss,raw,amount,ratio,risk
