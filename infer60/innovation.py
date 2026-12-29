"""Exterior prediction checks for competing laws with a nuisance drift.

The observation operator always withholds one complete final *increment*.
The earlier level at that station remains available, as do the other final
increment observations. The drift coefficient is re-fitted for each holdout
by a rank-one update. This stage never sees an interior label.
"""
from functools import lru_cache
import numpy as np
from scipy.special import j0
import torch
from torch import nn
from reach53.aperture import CORE,GAPS,design
from .pencil import WIDTH,N,moment,power

# Seven length regimes with a frequency shell, independent changes,
# parabolic propagation and four unknown signed translation directions.
TYPES=("free","laplace","drift","band","ring","rough")
SCALES=(1.7,3.2,5.3,8.,12.,18.,32.)
SPECS=tuple((l,k,d) for l in SCALES for k in TYPES for d in range(4 if k=="drift"else 1))
ATTRS=len(TYPES)+16


def covariance(z,spec):
    length,kind,direction=spec
    if kind in ("ring","rough"):
        r=np.linalg.norm(z[:,None]-z,axis=2)/length
        if kind=="ring":
            u=.78*j0(1.7*r)+.22*j0(3.1*r)
        else:
            u=(1.+r)*np.exp(-r)
        return u,0.*u,u
    a,c,b=moment(z,length,kind,direction)
    return a,np.sqrt(.91)*c,.91*b+.09*a


def index(z):
    i=np.flatnonzero((z[:,2]==0)&(np.arange(len(z))!=26))
    j=[np.flatnonzero((z[:,2]==-1)&(z[:,:2]==z[k,:2]).all(1)).item()for k in i]
    n=len(i)
    assert n in (24,32)
    a=z[i,:2]+.5
    assert np.allclose(a.mean(0),0)
    raw=np.full((2,WIDTH),-1,int)
    raw[0,:n]=j
    raw[1,:n]=i
    raw[:,n:]=raw[:,0:1]
    return raw,a


def linear(a,spec,noise=.0012):
    n=len(a)
    coords=np.vstack((a,np.asarray(CORE)+.5))
    # Separate unknown additive offsets on the previous level and on its
    # increment. Target rows are centered in the 16-dimensional core.
    u,c,v=covariance(coords,spec)
    center=np.eye(N)-1./N
    def gls(k):
        q=np.linalg.inv(k)
        b=q.sum(1)
        m=q-np.outer(b,b)/b.sum()
        assert np.abs(m.sum(1)).max()<1.e-6
        return (m+m.T)*.5
    h=gls(u[:n,:n]+noise*.4*np.eye(n))
    m=c[:,:n]@h
    residual=v-m@c[:,:n].T
    residual=.5*(residual+residual.T)
    g=gls(residual[:n,:n]+noise*np.eye(n))
    r=center@residual[n:,:n]@g
    s=center@m[n:]-r@m[:n]
    t=center@(residual[n:,n:]-r@residual[:n,n:])@center
    assert np.linalg.eigvalsh(t).min()>-1.e-6
    prior=np.trace(center@v[n:,n:]@center)/N
    assert prior>0.
    def padded(b,width=WIDTH):
        return np.pad(b,((0,width-len(b)),(0,WIDTH-n)))
    block=np.stack((np.vstack((padded(g@m[:n]),padded(m[:n]),padded(s,N))),
                    np.vstack((padded(g),np.zeros((WIDTH,WIDTH)),padded(r,N)))))
    diag=np.zeros(WIDTH)
    diag[:n]=g.diagonal()
    meta=np.array([n,max(0.,np.trace(t)/N),prior,np.log(spec[0]),
                   *[float(spec[1]==s_)for s_ in TYPES]])
    return block,diag,meta


@lru_cache(maxsize=1)
def library():
    raw=[]
    mat=[]
    diag=[]
    meta=[]
    for gap in GAPS:
        for z in design(gap):
            j,a=index(z)
            mapping,d,u=zip(*(linear(a,s) for s in SPECS))
            raw.append(j)
            mat.append(np.stack(mapping).transpose(1,3,0,2).reshape(2,WIDTH,-1))
            diag.append(d)
            meta.append(u)
    values=[torch.as_tensor(np.stack(raw),dtype=torch.long)]
    for seq in (mat,diag,meta):values.append(torch.as_tensor(np.stack(seq),dtype=torch.float32))
    return tuple(values)


class Check(nn.Module):
    def __init__(self):
        super().__init__()
        for name,x in zip(("pick","maps","diag","meta"),library()):
            self.register_buffer(name,x,persistent=False)
        self.register_buffer("indices",torch.arange(WIDTH),persistent=False)

    def forward(self,packet,frozen=False):
        code=packet[:,75].long()
        idx=self.pick.index_select(0,code)
        raw=packet[:,:75].gather(1,idx.flatten(1)).view(-1,2,WIDTH)
        prev,now=raw.unbind(1)
        d=now-prev
        meta=self.meta.index_select(0,code)
        n=meta[:,:,:1]
        mask=(self.indices[None,:]<n[:,0]).to(packet.dtype)
        v=torch.stack((prev,d),1)
        # Centering in addition to the intercept projector makes the
        # arithmetic stable even for large common offsets.
        v=(v-v[:,:,:1])*mask[:,None]
        v=(v-v.sum(2,True)/n[:,:1])*mask[:,None]
        std=(v.square().sum(2,True)/n[:,:1]).clamp_min(1.e-36).sqrt()
        w=v/std
        q=self.maps.index_select(0,code).reshape(len(packet)*2,WIDTH,-1)
        z=torch.bmm(w.reshape(-1,1,WIDTH),q).view(len(packet),2,len(SPECS),2*WIDTH+N)
        gu,x,b=z[:,0].split((WIDTH,WIDTH,N),2)
        gd,_,r=z[:,1].split((WIDTH,WIDTH,N),2)
        if frozen:gu,x,b=0.*gu,0.*x,0.*b
        df=n-1.
        u=(gu*x).sum(2,True).clamp_min(0.)
        inv=(1.+u).reciprocal()
        cross=(gu*w[:,1:2]).sum(2,True)
        slope=inv*cross
        pred=r+slope*b
        # Exact leave-one-increment-out errors under fixed level features.
        h=self.diag.index_select(0,code)
        precision=(h-gu.square()*inv).clamp_min(1.e-6)
        hd=gd-gu*slope
        residual=hd/precision
        innovation=residual*mask[:,None]
        weighted=(innovation*hd).sum(-1,True)/n
        mean_err=innovation.square().sum(2,True)/n
        mae=innovation.abs().sum(2,True)/n
        worst=innovation.abs().amax(2,True)
        # Out-of-station error and loss-concentration statistics. Pruning
        # a law by these quantities alone is an ablation, never a proof.
        scale=(w[:,1:2]*hd).sum(-1,True).clamp_min(1.e-7)/df
        live=precision*mask[:,None]
        logvol=(precision.log()*mask[:,None]).sum(2,True)/n
        relative=.5*(logvol-weighted.clamp_min(1.e-9).log())
        explain=(cross*slope/((w[:,1:2]*gd).sum(2,True).clamp_min(1.e-10))).clamp(0.,1.)
        sigma=scale*(meta[:,:,1:2]+power(b)*inv)
        attrs=torch.cat([meta[:,:,3:],relative,relative-relative.amax(1,True),
              (1.e-8+mean_err).log(),(mae+1.e-6).log(),worst.log1p(),explain,
              (weighted+1.e-7).log(),logvol,(u/df).log1p(),slope.abs().log1p(),
              power(pred).log1p(),(sigma+1.e-8).log(),(meta[:,:,1:2]/meta[:,:,2:3]).clamp(0.,1.),
              power(b*slope).log1p(),(live.amax(2,True)/n).log1p()],2)
        assert attrs.shape[2]==ATTRS
        unit=std[:,1:2]
        return pred*unit,attrs,sigma.clamp_min(0.).sqrt()*unit,relative,innovation
