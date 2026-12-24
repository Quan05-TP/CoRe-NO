"""Learn an observable subspace on the exterior and transport its coefficients.

Members of a training quartet share a random start. The order of
the contrasts never enters the forward method. The context, latent
coordinates, transfer and confidence all depend on ONE x. In contrast
to a decoder that can rotate each target by any angle, each component
of the change lives on a prescribed temporal quadrature, transported
from its seed with a phase increment shared across depths. Two ports
allow both signs of phase velocity. A separate static path is explicit.
"""
import math
import numpy as np
import torch
from torch import nn
from . import strong as S
O,P,C,R,T=S.O,S.P,S.C,S.R,S.T
D=R.S.changes
NAMES=("Inward","Stationary","Independent","Reverse","NoScale","NoMap","NoPhase",
       "NoStatic","Direct","NoPair","NoMetric","Low","High","Neutral","Even",
       "Fixed","Wrong","Free","Small","Response")


def whiten(data,mode,neutral=False):
    # Fit moments of centered exterior levels and point differences
    # without using any interior value. Four views share one transform.
    dev=data[0].device
    index=torch.as_tensor(O.grid(mode)[0],device=dev)
    diff=torch.as_tensor(D(mode),device=dev,dtype=torch.float64)
    moment=torch.zeros((3,84,84),dtype=torch.float64,device=dev)
    total=0
    for z in data:
        for g in z[:49152].split(4096):
            x=g[:,:,:75].double()
            if neutral:
                h=x-x.mean(-1,keepdim=True)
            else:
                h=x-.5*torch.sigmoid((x.mean(-1,keepdim=True)-.244)*19.)
            y=h/(h.square().mean(-1,keepdim=True)+.000025).sqrt()
            v=x@diff
            q=v-v.mean(1,keepdim=True)
            a=R.H.reindex(torch.stack((y,v,q)),index).reshape(3,-1,84)
            moment+=a.transpose(1,2)@a
            total+=a.shape[1]
    M=moment/total
    ratio=M[1].trace()/M[2].trace().clamp_min(1.e-10)
    G=torch.stack([M[0],.60*M[1]+.40*ratio*M[2]])
    u,v=torch.linalg.eigh(G)
    ridge=u.mean(1,keepdim=True).clamp_min(1.e-8)*u.new_tensor([[.003],[.018]])
    w=(v*(u.clamp_min(0.)+ridge).rsqrt().unsqueeze(1))@v.transpose(1,2)
    return w.float()


def templates():
    # q=0 and q=1 are real. For q=2,3 each port sends a true
    # temporal quadrature pair. A direction-independent energy term
    # cannot counterfeit a phase shift. Basis is orthonormal.
    a=T.basis()
    idx=np.arange(160).reshape(5,4,2,4)
    order=np.concatenate((idx[...,:2].ravel(),idx[...,2:].ravel()))
    return torch.tensor(a[:,order].T.copy(),dtype=torch.float32)


def unit(t):
    return (1.-t.square())/(1.+t.square()),2.*t/(1.+t.square())


def propagate(w,g,scheme):
    # magnitude/phase axes (...,gate,band,port,real+imag)
    # 2 incoming directions per port and four different wave numbers
    # per direction. One phase per direction across all five depths.
    n,k=w.shape[:2]
    u=w.reshape(n,k,4,2,2,4,2)
    a,b,d,e=g.reshape(n,1,4,2,2,4,4).unbind(-1)
    if scheme=="NoPhase":
        a=0.*a
    if scheme=="NoScale":
        d=d*0.
        e=e*0.
    if scheme=="Fixed":
        a=a*0.
        b=b*0.
        d=d*0.
        e=e*0.
    phase=unit(.32*a)
    # A bounded correction to four non-uniform frequency nodes.
    # Using signed base phase makes the two directions distinct.
    v,c=phase
    return u,v,c,b,d,e


class Response(nn.Module):
    def __init__(self,scheme,mode,white,d=384):
        super().__init__()
        self.scheme=scheme
        self.mode=mode
        self.action_only=scheme in ("NoStatic",)
        self.free=scheme in ("Independent","Free")
        self.static_only=scheme in ("Direct",)
        m,p=O.grid(mode)
        self.register_buffer("map",torch.tensor(m))
        self.register_buffer("restore",torch.tensor(p))
        self.register_buffer("core",torch.from_numpy(P.I.CORE.copy()))
        self.register_buffer("white",white)
        self.register_buffer("diff",torch.tensor(D(mode),dtype=torch.float32))
        self.register_buffer("flip",torch.tensor([0.,0.,1.,1.]))
        self.register_buffer("mask",self.map.ne(75).float())
        self.register_buffer("basis",templates())
        angle=np.pi*np.array([.04,.275,.55,.84])[None,:]*np.array([1.,-1.])[:,None]
        self.register_buffer("depth",torch.linspace(0.,1.,5).view(1,1,5,1,1,1))
        self.register_buffer("omega",torch.tensor(np.stack([np.cos(angle),np.sin(angle)]),dtype=torch.float32))
        self.register_buffer("shuffle",torch.tensor([3,1,4,0,2]))
        self.trunk=nn.Sequential(nn.Linear(344,d),*(C.Unit(d)for _ in range(4)),nn.LayerNorm(d))
        if not self.action_only:
            self.ref=nn.Sequential(nn.Linear(d,768),nn.SiLU(),nn.Linear(768,160))
        if not self.static_only:
            self.project=nn.Linear(84,384,bias=False)
            self.control=nn.Sequential(nn.Linear(d,640),nn.SiLU(),nn.Linear(640,768))
            self.send=nn.Linear(384,160 if self.free else 208,bias=False)
            if not self.free:
                self.params=nn.Linear(d,256)
        self.probe=nn.Sequential(nn.Linear(d+80,224),nn.SiLU(),nn.Linear(224,9))

    def features(self,x):
        m=x.mean(-1,keepdim=True)
        p=torch.sigmoid(19.*(m-.244))
        v=x@self.diff
        h=x-p*.5
        if self.scheme=="Neutral":
            h=x-m
            p=p*0.
        f=1.-2.*p*self.flip[None]
        if self.scheme=="Even":
            f=1.+f*0.
        def rms(z,reg):
            return (z.square().mean(1,keepdim=True)+reg).sqrt()
        a=rms(x[:,:8]-x[:,8:16],1.e-7)
        s=rms(h,.000025)
        r=rms(v,.000001)
        amp=(.11*s.square()+a.square()+.000004).sqrt()
        index=self.map
        z=O.project(h/s,index)*f[...,None]
        vel=O.project(v/r,index)*f[...,None]
        extra=torch.cat([p,torch.log(20.*s),torch.log(a/s),torch.log(40.*amp),
                         torch.log(r/s),torch.log(40.*r),a/s,r/s],1)
        u=torch.cat([z,z@self.white[0],vel,self.mask.expand(len(x),-1,-1),
                     extra[:,None].expand(-1,4,-1)],2)
        return u,f,amp*40.

    def waves(self,u,g):
        n,k=u.shape[:2]
        scheme=self.scheme
        # Build complex travel factors once, then apply to all
        # contrast directions without changing the conditioning record.
        amps,c,s,b,d,e=propagate(u,g,scheme)
        r,i=self.omega.unbind(0)
        v=c*r-s*i
        j=c*i+s*r
        if scheme=="Stationary":
            v=0.*v+1.
            j=0.*j
        if scheme=="Reverse":
            j=-j
        # Only one amplitude per latent component per path.
        damping=torch.sigmoid(2.35+.7*b)*1.08
        a,f=v*damping,j*damping
        a2,f2=a*a-f*f,2.*a*f
        a3,f3=a*a2-f*f2,a*f2+f*a2
        a4,f4=a2*a2-f2*f2,2.*a2*f2
        A=torch.stack((a*0.+1.,a,a2,a3,a4),2)
        F=torch.stack((f*0.,f,f2,f3,f4),2)
        x,y=amps.unbind(-1)
        def apply(kappa):
            alpha,beta=kappa
            p=alpha.unsqueeze(2)*A-beta.unsqueeze(2)*F
            return p.sum((-1,-2))*.5
        val=torch.stack([apply((x,y)),apply((y,-x))],-1)
        # [n,k,depth,DCT band,wall,quadrature]. Adjacent transverse
        # modes exchange energy according to a trace-conditioned angle
        # that increases with depth. No frequency leakage into DC.
        def couple(q,g):
            t=g.mean((-1,-2))[:,:,None,:,:,None]
            c,s=unit(.36*t*self.depth)
            x,y=q[:,:,:,::2],q[:,:,:,1::2]
            return torch.stack((c*x-s*y,c*y+s*x),4).flatten(3,4)
        val=couple(val,d[:,:,::2])
        val=couple(val.roll(1,3),e[:,:,1::2]).roll(-1,3)
        if scheme=="Wrong":
            val=val.index_select(2,self.shuffle)
        return val.reshape(n,k,80)

    def apply_fixed(self,dx,f,w,g):
        # dx in physical units, before whitening. All four views
        # apply to the same record. Returns [n,4,k,160].
        n,l=dx.shape[:2]
        v=R.H.reindex(dx@self.diff,self.map).transpose(1,2)
        obs=v*f[:,:,None,None]
        z=obs@self.white[1]
        h=self.project(z)*w[:,:,None]
        a=self.send(h).reshape(n*4,l,-1)
        if not self.free:
            t=self.waves(a[:,:,80:],g.reshape(n*4,256))
            a=torch.cat([a[:,:,:80],t],-1)@self.basis
        return a.reshape(n,4,l,160)

    def invert(self,t,f):
        n,_,k,_=t.shape
        idx=self.restore[None,:,None].expand(n,-1,k,-1)
        return torch.gather(t,3,idx)*f[:,:,None,None]

    def forward(self,x):
        z,f,s=self.features(x)
        h=self.trunk(z)
        if not self.static_only:
            a,b=self.control(h).chunk(2,2)
            w=(a+.20)*b.sigmoid()
            if self.free:
                g=h[...,:0]
            else:
                g=self.params(h)
            r=self.apply_fixed(x[:,None],f,w,g)
            delta=self.invert(r,f)[:,:,0]
        else:
            w=g=h[...,:0]
            delta=h[:,:,:160]*0.
        if not self.action_only:
            b=self.ref(h)[:,:,None]*s[:,None,None]
            center=self.invert(b,f)[:,:,0]
        else:
            center=delta*0.
        v=center+delta
        p=v.mean(1)
        def core(x):
            return x.detach().index_select(-1,self.core)
        u=core(p)
        t=core(v)
        disp=core(delta).mean(1)
        disagreement=(t-u[:,None]).square().mean(1)
        q=self.probe(torch.cat([h.detach().mean(1),u,u.abs(),disagreement,
                                disp,disp.abs()],1))
        extra=(x,f,g.flatten(1),w.flatten(1)) if self.training else ()
        return p,torch.cat([q,delta.mean(1),v.flatten(1),*extra],1)


def contrast(z):
    return C.contrast(z)[:,1:]


def ratio(u,t,c,scheme,repeat):
    def pooled(y,dim):
        if dim is not None:
            y=y.index_select(-1,dim)
        return y.reshape(3,-1,repeat,3,y.shape[-1]).square().mean((1,2,4))
    def one(idx,eps):
        a=pooled(u-t,idx)
        b=pooled(t,idx)
        return a/b.clamp_min(eps)
    return one(c,.0001)+.18*one(None,.0002)


def objective(y,t,q,m):
    name=m.scheme
    probe,action,allviews,x,f=q[:,:9],q[:,9:169],q[:,169:809],q[:,809:884],q[:,884:888]
    # The three orthogonal responses are training targets only.
    hx,hy=contrast(x),contrast(t)
    a=contrast(y)
    i=m.core
    c=C.objective(y,t,probe[:,:6],m,pair=False)
    h=ratio(a,hy,i,name,1)
    common=C.contrast(y-t)[:,0].index_select(1,i)
    signal=C.contrast(t)[:,0].index_select(1,i)
    c0=common.reshape(3,-1).square().mean(1)/signal.reshape(3,-1).square().mean(1).clamp_min(.00008)
    aux=((allviews.reshape(-1,4,160)-t[:,None]).square().mean(-1)+.005).sqrt().mean()
    err=(a.detach()-hy).index_select(2,i)
    ok=err.square().mean(-1)<hy.index_select(2,i).square().mean(-1)
    truth=ok[:,None].expand(-1,4,-1).float()
    risk=nn.functional.binary_cross_entropy_with_logits(probe[:,6:].view(-1,4,3),truth)
    out=c+.033*c0.mean()+.13*aux+.044*risk
    wa,wb=.118,.047
    if name=="Low":
        wa,wb=.052,.018
    if name=="High":
        wa,wb=.24,.11
    if name in ("NoMap","Free","Direct","NoMotion"):
        wb=0.
    if name=="NoPair":
        wa,wb=0.,0.
    if name=="NoMetric":
        wa=0.
    out=out+wa*h.mean()
    if wb:
        n=len(x)
        w=q[:,-4*384:].reshape(n,4,384)
        g=q[:,888:-4*384].reshape(n,4,-1)
        dx=hx[:,None].expand(-1,4,-1,-1).reshape(n,3,75)
        goal=hy[:,None].expand(-1,4,-1,-1).reshape(n,3,160)
        field=m.apply_fixed(dx,f,w,g)
        z=m.invert(field,f).mean(1)
        out=out+wb*ratio(z,goal,i,name,4).mean()
    if name=="Response":
        out=out+.072*ratio(contrast(action),hy,i,name,1).mean()
    return out


def build(mode,name,data):
    assert name in NAMES
    w=torch.zeros(2,84,84)if data is None else whiten(data,mode,name=="Neutral")
    net=Response(name,mode,w,d=288 if name=="Small"else 384)
    return net,objective

def test():
    torch.set_num_threads(1)
    for mode in P.I.MODES[:2]:
        S.check(mode,NAMES,build)
        x=torch.randn(13,75)*.06
        x[8:]+=.5
        frames=[torch.randn(8,4,235)*.014 for _ in range(3)]
        net,_=build(mode,"Inward",frames)
        net.eval()
        with torch.no_grad():
            z,f,amp=net.features(x)
            h=net.trunk(z)
            g=net.params(h)
            a,b=net.control(h).chunk(2,2)
            w=(a+.20)*b.sigmoid()
            def act(t):
                return net.invert(net.apply_fixed(t,f,w,g),f).mean(1)
            q=torch.randn(13,2,75)*.02
            pred=act(q)
            torch.testing.assert_close(pred.sum(1),act(q.sum(1,keepdim=True))[:,0],
                atol=2.e-5,rtol=2.e-5)
            pos=P.I.sites()[P.I.arrays()[mode]]
            _,idx=np.unique(pos[:,:2],axis=0,return_inverse=True)
            still=torch.randn(13,1,len(set(idx)))[:,:,idx]
            assert act(still).abs().max()<2.e-5
            y,u=net(x)
            torch.testing.assert_close(u[:,9:169],act(x[:,None])[:,0])
            assert u.shape[1]==809
            print("frozen test",mode,"passed")


if __name__=="__main__":
    test()
