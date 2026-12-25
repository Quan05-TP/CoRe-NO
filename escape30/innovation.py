"""A scale-covariant conditional law for small internal changes.

Use the same-site changes for the unit of response. Normalize the
stationary profile separately. Store precomputed linear maps per
orientation, including presence masks. Neither a frame or a case
identifier nor the true amplitude of the change is given at prediction.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import channels as C, intake as I, orbit as O
from inverse29.response import maps
from inverse29.physics import graph
from . import response as E


def atlas(mode):
    ix,restore,avg=maps(mode)
    eye=np.eye(75)
    raw=I.sites()[I.arrays()[mode]]
    edges=graph(mode)[1]
    assert len(edges)==55
    a,b=raw[edges.argmax(1)],raw[edges.argmin(1)]
    assert (a[:, :2]==b[:, :2]).all() and (a[:,2]-b[:,2]==1).all()
    g=np.pad(eye,((0,1),(0,0)))[ix]
    # Rescale only values at present sites, averaging over precisely
    # those times that were measured in this orientation.
    count=avg@(ix!=75).astype(float).T
    base=(avg@g)/np.maximum(.05,count.T[:,:,None])
    shift=g-(ix!=75)[:,:,None]*base
    return edges.T,np.concatenate([g,shift],axis=1).astype("f4")


def normalize(x,ends,level_map,lift):
    a=x-x[:,:1]
    center=a-a.mean(1,keepdim=True)
    scale=center.square().mean(-1,keepdim=True).sqrt()
    h=center/scale.clamp_min(1.e-15)
    # Do *not* form differences with tensor core products. With a
    # stationary profile, a tiny derivative is lost in the TF32 round.
    delta=x.index_select(1,ends[0])-x.index_select(1,ends[1])
    norm=delta.square().mean(-1,keepdim=True).sqrt()
    r=norm/scale.clamp_min(1.e-15)
    d=delta/norm.clamp_min(1.e-15)
    level=(h@level_map).reshape(len(x),4,84)
    u=(d@lift).reshape(len(x),4,84)
    return level,u,r,scale


def basis(mode):
    ed,grid=atlas(mode)
    lead=ed.argmax(0)
    lag=ed.argmin(0)
    eye=np.eye(75)
    assert np.array_equal(ed.T,eye[lead]-eye[lag])
    # Reconstruct each centered site series from differences only.
    # The missingness mask remains independent of the measurements.
    obs=grid[:,84:].reshape(-1,75).astype(float).T
    lift=np.linalg.lstsq(ed.astype(float),obs,rcond=1.e-10)[0]
    assert np.max(np.abs(ed@lift-obs))<1.e-6
    return (torch.tensor(np.stack((lead,lag)),dtype=torch.long),
            torch.tensor(grid[:,:84].reshape(-1,75).T.copy()),
            torch.tensor(lift.copy(),dtype=torch.float32))


@torch.no_grad()
def stats(mode,data):
    ends,lv,lift=basis(mode)
    if data is None:
        return ends,lv,lift,torch.zeros(168,168)
    device=data[0].device
    pk=[ends.to(device),lv.to(device).double(),lift.to(device).double()]
    mom=torch.zeros((168,168),device=device,dtype=torch.double)
    n=0
    for z in data:
        for v in z[:65536].split(8192):
            p,q,_,_=normalize(v[:,0,:75].double(),*pk)
            x=torch.cat([p,q],2).reshape(-1,168)
            mom.add_(x.T@x)
            n+=len(x)
    eig,vec=torch.linalg.eigh(mom/n)
    white=(vec*(eig.clamp_min(0.)+.0025).rsqrt())@vec.T
    return ends,lv,lift,white.float()


class Tendencies(nn.Module):
    def __init__(self,mode,style,data):
        super().__init__()
        self.style=style
        self.scheme="Regular"
        self.whole=style
        self.denom=0.
        if style.startswith(("Dynamic","Mild","Heavy","Unit")):
            self.denom={"Dynamic":.46,"Mild":.14,"Heavy":1.45,"Unit":2.8}[
                             next(t for t in ("Dynamic","Mild","Heavy","Unit") if style.startswith(t))]
            style=style.replace("Dynamic","").replace("Mild","").replace("Heavy","").replace("Unit","")
            self.style=style
        self.k=8
        self.point=style in ("RateRef","LocalRef","RateDirect","OldRate","Radius")
        self.local=style in ("Amplify","LocalRef","Couple","AmplifyWide","Small")
        self.pair=style in ("Sections","Couple","RateDirect","Paired")
        self.width=384 if style in ("Small","Width") else 512
        self.gradient=style in ("ConnectedRate","Sections","Force","SharedRate")
        self.back=style in ("ConnectedRate","Force")
        self.explicit=style in ("Sections","Paired","ConnectedRate","Couple","Radius","Force","Small")
        w=self.width
        layers=3 if style=="Small" else 4
        ends,full,lift,white=stats(mode,data)
        self.register_buffer("edge",ends)
        self.register_buffer("lift",lift)
        self.register_buffer("full",full)
        self.register_buffer("white",white)
        for k,r in E.tables(mode).items():
            if k not in ("edge","station"):
                self.register_buffer(k,torch.as_tensor(r))
        self.register_buffer("pairs",torch.triu_indices(self.k,self.k,1))
        self.read=nn.Sequential(nn.Linear(432,w),*(C.Unit(w)for _ in range(layers)),nn.LayerNorm(w))
        self.out=nn.Sequential(nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,160))
        self.probe=nn.Sequential(nn.Linear(w+48,224),nn.SiLU(),nn.Linear(224,6))
        if not self.point:
            self.head=nn.Sequential(nn.Linear(w,256),nn.SiLU(),nn.Linear(256,self.k*16))
        if self.explicit:
            # Separate background and moving signal. Context selects the
            # rotation of an actually measured disturbance across scales.
            self.launch=nn.Linear(168,256,bias=False)
            self.phase=nn.Linear(w,384)
            self.move=nn.Linear(256,160,bias=False)

    def features(self,x):
        lev,inc,r,size=normalize(x,self.edge,self.full,self.lift)
        sp=r.clamp_min(1.e-8)
        f=(sp.log()*.55).clamp(-7.,2.)
        m=x.mean(1,keepdim=True)
        prob=(19.*(m-.244)).sigmoid()
        if self.style in ("Invariant","Radius"):
            prob=0.*prob
        sign=1.-2.*prob[:,None]*self.flip
        # Distinguish a genuinely small derivative from an arbitrary
        # change of input units. A local scale has a known native bias.
        native=x-.5*prob
        mag=E.root(native,.000025)
        coarse=O.project(native/mag,self.index)
        base=coarse if self.local else lev
        if self.style=="NoLevel":base=base*0.
        if self.style=="NoMotion":inc=inc*0.
        raw=torch.cat([base,inc],2)*sign
        study=torch.cat([lev,inc],2)*sign
        if self.style=="NoLevel":study=raw
        z=study@self.white
        a=E.root(inc,.000001)
        b=E.root(lev,.000001)
        recent=E.root((x[:,:8]-x[:,8:16])/size.clamp_min(1.e-9))/sp
        aux=torch.cat([prob,r,f,r.sqrt(),recent.clamp_max(10.),
                       (lev[:,0,:8]*lev[:,0,8:16]).mean(1,keepdim=True)],1)
        cn=torch.cat((a,b,E.root(z),E.root(raw),
                      (inc*lev).mean(2,keepdim=True),(base*lev).mean(2,keepdim=True)),2)
        if self.local:
            cn=torch.cat([cn[:,:,:4],(mag*20.).log()[:,None].expand(-1,4,1),
                          ((m-.5*prob)/mag)[:,None].expand(-1,4,1)],2)
        inp=torch.cat([raw,z,self.mask.expand(len(x),-1,-1),cn,aux[:,None].expand(-1,4,-1)],2)
        mult=size*r*40.
        if self.style=="OldRate":mult=size*(r.square()+.076).sqrt()*40.
        return inp,sign,mult

    def outputs(self,x):
        inp,f,mult=self.features(x)
        h=self.read(inp)
        v=self.out(h)
        if self.explicit:
            q=self.launch(inp[:,:,:168])
            a,b=q.chunk(2,2)
            p,s,k=self.phase(h).chunk(3,2)
            k=(.84*k).tanh()
            u=2./(1.+k.square())
            co,si=u-1.,u*k
            result=torch.cat(((a*co-b*si)*p.tanh(),(b*co+a*si)*s.tanh()),2)
            v=v+.16*self.move(result)
        g=f*mult[:,None]
        v=v.gather(2,self.undo[None].expand(len(x),-1,-1))*g
        field=v.mean(1)
        b=v.detach().index_select(2,self.core)
        m=b.mean(1)
        probe=self.probe(torch.cat([h.detach().mean(1),m,m.abs(),(b-m[:,None]).square().mean(1)],1))
        if self.point:return field,probe,v,b,mult
        shape=self.head(h if self.gradient else h.detach()).reshape(len(x),4,self.k,16)
        shape=shape.gather(3,self.inner[None,:,None].expand(len(x),-1,self.k,-1))
        parts=(shape*g[:,:,None]).mean(1)
        if self.style=="Recenter":parts=parts-parts.mean(1,keepdim=True)
        center=field.index_select(1,self.core) if self.back else m
        return field,probe,v,parts+center[:,None],mult

    def forward(self,x):
        p,q,v,z,mult=self.outputs(x)
        if not self.training:
            return p,q
        return p,torch.cat([q,v.flatten(1),z.flatten(1),mult],1)


def loss(p,y,q,net):
    c=net.core
    u=p.index_select(1,c)
    t=y.index_select(1,c)
    view=q[:,6:646].reshape(len(p),4,160)
    probe=q[:,:6]
    # A scale-aware score is important for intermittently moving fields.
    # A common weight for a whole quartet of examples is permitted for
    # training. No test case occurs in the same graph as its siblings.
    mag=E.root(y).reshape(-1,4).mean(1,keepdim=True)
    weight=torch.rsqrt(mag+.006).clamp(.25,6.)
    def avg(score):
        return (weight*score.reshape(-1,4)).mean()
    base=E.root(u-t,.000005)
    aux=E.root(p-y,.000012)
    obj=avg(base+.34*aux)+.14*E.root(view-y[:,None],.0001).mean()
    if net.pair:
        obj+=.41*O.loss(p,y,q[:,:646],net)
    else:
        obj+=.15*C.objective(p,y,probe,net,pair=False)
    if not net.point:
        z=q[:,646:-1].reshape(-1,net.k,16)
        obj+=.28*avg(E.energy(z,t,net.pairs))
    if net.denom:
        # Proper conditional score in units of local motion. The
        # denominator only sees x. It is constant over all candidate y.
        scale=q[:,-1:].clamp_min(1.e-7)
        d=E.root((u-t)/scale,.00002)+.28*E.root((p-y)/scale,.00008)
        if not net.point:
            d=d+.40*E.energy(z/scale[:,None],t/scale,net.pairs)
        obj=(obj+net.denom*d.mean())/(1.+net.denom)
    return obj


def build(mode,key,data=None):
    return Tendencies(mode,key,data),loss
