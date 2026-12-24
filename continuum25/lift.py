"""Project conditional response operators to a reflection group.

Only representations of the 75 observed values are transformed. No
missing value is inferred by a mirror lookup. Masks accompany the
feature and the difference channels. The displacement map carries
no bias. Thus the prediction of a frozen local operator has exact
zero point and superposition properties, including across reflections.
"""
import numpy as np
import torch
from torch import nn
from . import practice as P, channels as C, orbit as O, rates as R, secant as S

NAMES=("Lift","NoPhase","NoMix","Free","Pure","Zero","Shallow","Single","Loose",
       "NoTrace","Broad","Hard","Offset","NoCenter","NoSign","NoGate","Faint",
       "Temperature","Pressure","Affine","NoDirection","Identity","Penalized","Extra")


def reindex(x,index):
    # (...,75) -> (...,4,84), with 84 the size of a padded orbit.
    z=nn.functional.pad(x,(0,1))
    return z.index_select(-1,index.flatten()).reshape(*x.shape[:-1],4,84)


def calibrate(data,mode):
    # We must form temporal differences on actual receiver pairs in
    # each layout first. A missing reading never supplies an increment.
    device=data[0].device
    pos=torch.tensor(O.grid(mode)[0],device=device)
    t=torch.tensor(S.changes(mode),device=device,dtype=torch.float64)
    g=torch.zeros((3,84,84),device=device,dtype=torch.float64)
    k=0
    for z in data:
        for a in z[:65536].split(4096):
            x=a[:,:,:75].double()
            u=x-x.mean(2,keepdim=True)
            v=x@t
            q=v-v.mean(1,keepdim=True)
            cubes=reindex(torch.stack([u,v,q]),pos)
            m=cubes.reshape(3,-1,84)
            g.add_(m.transpose(1,2)@m)
            k+=m.shape[1]
    g/=k
    z=g[1].trace()/g[2].trace().clamp_min(1.e-12)
    g[1]=.6*g[1]+.4*z*g[2]
    s,w=torch.linalg.eigh(g[:2])
    reg=s.mean(1,keepdim=True).clamp_min(1.e-9)*.011
    e=(w*(s.clamp_min(0.)+reg).rsqrt().unsqueeze(-2))@w.transpose(1,2)
    return e.float()


class Lift(nn.Module):
    def __init__(self,scheme,mode,metric,d=320,k=384):
        super().__init__()
        self.scheme=scheme
        self.packet=scheme in ("Lift","NoPhase","NoMix","NoTrace","Broad","Extra","NoDirection")
        self.offset=scheme in ("Offset","Affine")
        a,b=O.grid(mode)
        self.register_buffer("map",torch.tensor(a,dtype=torch.int64))
        self.register_buffer("mask",self.map.ne(75).float())
        self.register_buffer("restore",torch.tensor(b,dtype=torch.int64))
        self.register_buffer("metric",metric)
        self.register_buffer("core",torch.from_numpy(P.I.CORE.copy()))
        self.register_buffer("basis",R.modes())
        self.register_buffer("flip",torch.tensor([0.,0.,1.,1.]))
        self.register_buffer("diff",torch.tensor(S.changes(mode),dtype=torch.float32))
        self.trunk=nn.Sequential(nn.Linear(344,d),*(C.Unit(d)for _ in range(4)),nn.LayerNorm(d))
        self.read=nn.Linear(84,k,bias=False)
        self.gates=nn.Sequential(nn.Linear(d,k*2),nn.SiLU(),nn.Linear(k*2,2*k))
        self.decode=nn.Linear(k,160,bias=False)
        if self.packet:
            self.angles=nn.Linear(d,32)
        if self.offset:
            self.base=nn.Sequential(nn.Linear(d,640),nn.SiLU(),nn.Linear(640,160))
        self.probe=nn.Sequential(nn.Linear(d+64,224),nn.SiLU(),nn.Linear(224,9))

    def features(self,x):
        level=x.mean(1,keepdim=True)
        a=x-level
        y=x@self.diff
        p=torch.sigmoid(22.*(level-.24))
        if self.scheme=="Pressure":
            p=p*0.
        if self.scheme=="Temperature":
            p=p*0.+1.
        if self.scheme=="NoCenter":
            p=p*0.
            level=level*0.
        polarity=1.-2.*p*self.flip[None]
        s=(a.square().mean(1,keepdim=True)+2.5e-5).sqrt()
        v=(y.square().mean(1,keepdim=True)+2.e-6).sqrt()
        u=((x[:,:8]-x[:,8:16]).square().mean(1,keepdim=True)+2.e-6).sqrt()
        full=reindex(a,self.map)*polarity[...,None]
        vel=reindex(y,self.map)*polarity[...,None]
        orient=(level-.5*p)*polarity
        scalar=torch.cat([p,torch.log(20.*s),torch.log(v/s),torch.log(u/s),u/s,v/s,
                          torch.log(v*40.)],1)
        feat=torch.cat([full/s[:,None],full@self.metric[0],vel/v[:,None],
                        self.mask.expand(len(x),-1,-1),scalar[:,None].expand(-1,4,-1),
                        orient[...,None]*5.],2)
        return feat,polarity

    def action(self,x,w,g,flip):
        # x [N, S, 75]. Read and orient each secant. Reuse the
        # conditional transfer fixed by a single original input.
        n,l=x.shape[:2]
        obs=x@self.diff
        if self.scheme=="Affine":
            obs=obs+.15*(x-x.mean(-1,keepdim=True))
        z=reindex(obs,self.map).transpose(1,2)
        z=z*flip[:,:,None,None]
        h=self.read(z@self.metric[1])*w[:,:,None]
        v=self.decode(h)
        if self.packet:
            v=R.Transport.rotate(self,v.reshape(n*4,l,160),g.reshape(n*4,32)).reshape(n,4,l,160)
        return v

    def combine(self,v,flip):
        n,_,s,_=v.shape
        ids=self.restore[None,:,None].expand(n,-1,s,-1)
        oriented=torch.gather(v,3,ids)*flip[:,:,None,None]
        if self.scheme=="Identity":
            return oriented[:,0],oriented
        return oriented.mean(1),oriented

    def forward(self,x):
        feat,flip=self.features(x)
        h=self.trunk(feat)
        a,b=self.gates(h).chunk(2,2)
        w=(a+.25)*b.sigmoid()
        if self.scheme=="NoGate":
            w=a
        g=self.angles(h)if self.packet else h[:,:,:32]*0.
        if self.scheme=="NoMix":
            g=g.reshape(-1,4,8,4)
            g=torch.cat([g[...,:2],0.*g[...,2:]],3).flatten(2)
        if self.scheme=="NoDirection":
            g=g.reshape(-1,4,4,2,4).mean(3,keepdim=True).expand(-1,-1,-1,2,-1).flatten(2)
        v=self.action(x[:,None],w,g,flip)
        if self.offset:
            v=v+self.base(h)[:,:,None]
        y,a=self.combine(v,flip)
        p=y[:,0]
        u=p.detach().index_select(1,self.core)
        t=a[:,:,0].detach().index_select(2,self.core)
        spread=(t-u[:,None]).square().mean(1)
        score=self.probe(torch.cat((h.detach().mean(1),u,u.abs(),spread,t.abs().mean(1)),1))
        return p,torch.cat([score,x,flip,g.flatten(1),w.flatten(1),a.flatten(1)],1)


def loss(p,y,q,model,pair=True):
    name=model.scheme
    s,x,flip,g,w,views=q.split([9,75,4,128,q.shape[1]-856,640],1)
    base=C.objective(p,y,s[:,:6],model,pair=False)
    c=model.core
    n=len(x)
    def power(z):
        r=z.reshape(3,-1,3,z.shape[-1])
        return r.square().mean((1,3))
    def relative(a,b):
        z=power(a-b)/power(b).clamp_min(.0002)
        u,v=a.index_select(-1,c),b.index_select(-1,c)
        return power(u-v)/power(v).clamp_min(.0001)+.22*z
    def contrasts(z):
        return C.contrast(z)[:,1:]
    solution=contrasts(y)
    predicted=contrasts(p)
    # A second score tracks whether the signed contrast is better
    # than zero for the quartet to which this singleton belongs.
    u=predicted.detach().index_select(2,c)
    t=solution.index_select(2,c)
    ok=(u-t).square().mean(2)<t.square().mean(2)
    repeat=ok[:,None].expand(-1,4,-1)
    probe=nn.functional.binary_cross_entropy_with_logits(s[:,6:9].reshape(-1,4,3),repeat.float())
    v=views.reshape(-1,4,160)
    view=((v-y[:,None]).square().mean(-1)+.003).sqrt().mean()
    wa,wb=.115,.066
    if name in ("NoTrace","Pure","Zero"):
        wb=0.
    if name in ("Broad","Hard"):
        wa=.24
    if name in ("Zero","NoSign"):
        wa=0.
    if name=="Faint":
        wa,wb=.033,.025
    if name=="Single":
        wa,wb=.055,.15
    if name=="Extra":
        wb=.16
    if name=="Penalized":
        wb=.19
    if name=="Loose":
        wb=.012
    weight=0. if name=="Shallow"else .1
    total=base+.045*probe+wa*relative(predicted,solution).mean()+weight*view
    if wb:
        dx=contrasts(x)[:,None].expand(-1,4,-1,-1).reshape(n,3,75)
        v=model.action(dx,w.view(n,4,-1),g.view(n,4,-1),flip)
        forecast,_=model.combine(v,flip)
        truth=solution[:,None].expand(-1,4,-1,-1).reshape(n,3,160)
        total=total+wb*relative(forecast,truth).mean()
    return total


def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(63375)
    rows=[torch.randn(12,4,235)*.05 for _ in range(3)]
    rows[-1][:,:,:75]+=.5
    v=torch.cat(rows).flatten(0,1)
    x,y=v[:,:75],40.*v[:,75:]
    for mode in P.I.MODES[:2]:
        w=calibrate(rows,mode)
        pos=P.I.sites()[P.I.arrays()[mode]]
        _,idx=np.unique(pos[:,:2],axis=0,return_inverse=True)
        still=torch.randn(3,len(set(idx)))[:,idx]
        for k in NAMES:
            m=Lift(k,mode,w)
            p,q=m(x)
            z=loss(p,y,q,m)
            z.backward()
            assert torch.isfinite(z)
            assert all(t.grad is not None and torch.isfinite(t.grad).all()for t in m.parameters())
            with torch.no_grad():
                if not m.offset:
                    torch.testing.assert_close(m(still)[0],torch.zeros(3,160),atol=1.e-5,rtol=1.e-5)
                torch.testing.assert_close(p[:1],m(x[:1])[0],atol=1.e-5,rtol=2.e-5)
                pp,r=m(x.flip(0))
                torch.testing.assert_close(q[:,:9],r.flip(0)[:,:9],atol=1.e-5,rtol=2.e-5)
            print(mode,k,float(z),sum(n.numel()for n in m.parameters()))
    print("passed")


if __name__=="__main__":
    smoke()
