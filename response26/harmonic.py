"""A single-trace readout with a distinct observer for the sibling defect.

No exchange, batching, calibration, or counterpart is needed to compute a
prediction. The long and short temporal choices use the same network design.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import lift as L, response as R, trial as T
from . import sibling as S

C, O, I = L.C, L.O, T.I
KINDS = ("Mean", "Target", "TargetCold", "Correct", "Absolute", "Sharp", "Mild",
         "Balance", "One", "Mix", "Square", "Uniform", "Repeat", "Joint", "Centered",
         "Separate", "Detached", "Forecast", "Exchange", "Free", "NoPhase", "NoBand",
         "Static", "NoMotion", "Wrong", "Value", "Blind")


def windows():
    # A learned response changes the complex fast component and the
    # real trend separately. Columns are in wall-first order inside
    # each depth. Transform back to signed physical coordinates.
    basis = R.T.basis().reshape(160,5,4,2,4)
    return torch.tensor(basis.transpose(0,1,4,3,2).reshape(160,160).T.copy(), dtype=torch.float32)


def pair(c,s,r,i):
    return r*c-i*s, i*c+r*s


def unit(v):
    # Cayley chart of a rotation including a fixed zero and no angle wraps.
    t = v.square()
    return (1.-t)/(1.+t), 2.*v/(1.+t)


class Path(nn.Module):
    """A bank of five conditional matrix responses in a distance frame.

    Two spatial bands form one pair. The two pairs are exchanged in
    the next basis. Each update has a real positive gain and, only in
    the fast channel, a relative quadrature shift. The motion in the
    second channel is a deformation of the first, not an independent fit
    of an arbitrary phase at every depth.
    """
    def __init__(self,d,version):
        super().__init__()
        self.version = version
        self.angles = nn.Linear(d,64)
        self.register_buffer("dist",torch.linspace(0.,1.,5).view(1,5,1,1))
        self.register_buffer("basis",windows())

    @staticmethod
    def scatter(z,h):
        # z (n,d,t,side,band)  h (n,d,side,2)
        c,s = unit(h.unsqueeze(2))
        a,b = pair(c,s,z[...,::2],z[...,1::2])
        return torch.stack((a,b),-1).flatten(-2)

    def forward(self,z,h):
        # Do not infer a physical coefficient from any learned angle.
        # Use depth=d/4 to include the tied reference at d=0.
        v = self.angles(h).reshape(-1,2,4,8)
        offset,rate,early,late,drift,spread,gain,decay = v.unbind(-1)
        a = z.reshape(-1,5,4,2,4)
        d = self.dist
        if self.version == "Wrong":
            d = (4.*d).roll(2,1)*.25
        if self.version == "Static":
            d = d*0.
        q = .45*offset[:,None]+.64*d*rate[:,None]
        if self.version == "NoPhase":
            q = q*0.
        c,s = unit(q)
        b,r,u,w = a.unbind(2)
        i,j = pair(c,s,u,w)
        a = torch.stack([b,r,i,j],2)
        if self.version == "NoBand":
            early,late,drift,spread = [t*0. for t in (early,late,drift,spread)]
        phi = .24*(early[:,None]+d*drift[:,None])
        psi = .24*(late[:,None]+d*spread[:,None])
        # First split into two band pairs, then mix across pairs.
        a = self.scatter(a,phi[...,:2])
        a = self.scatter(a.roll(-1,-1),psi[...,:2]).roll(1,-1)
        a = self.scatter(a,phi[...,2:])
        a = self.scatter(a.roll(-1,-1),psi[...,2:]).roll(1,-1)
        w = 2.*(gain[:,None]-.75*d*decay[:,None]).sigmoid()
        return ((a*w.unsqueeze(2)).flatten(1)@self.basis).reshape_as(z)


class Site(nn.Module):
    """An exterior observer. The transformed velocity uses actual endpoints."""
    def __init__(self,mode,w,d=320):
        super().__init__()
        m,v = O.grid(mode)
        self.register_buffer("take",torch.from_numpy(m))
        self.register_buffer("mask",self.take.ne(75).float())
        self.register_buffer("undo",torch.from_numpy(v))
        self.register_buffer("sign",torch.tensor([0.,0.,1.,1.]))
        self.register_buffer("moment",w)
        self.register_buffer("diff",torch.tensor(R.D(mode),dtype=torch.float32))
        self.encoder = nn.Sequential(nn.Linear(344,d),*(C.Unit(d) for _ in range(4)),nn.LayerNorm(d))

    def features(self,x,neutral=False):
        mu = x.mean(1,keepdim=True)
        d = x-mu
        v = x@self.diff
        pilot = x[:,:8]-x[:,8:16]
        prob = torch.sigmoid(22.*(mu-.24))
        if neutral:
            prob,mu = prob*0.,mu*0.
        f = 1.-2.*prob*self.sign[None]
        def rms(t,e):
            return (t.square().mean(1,keepdim=True)+e).sqrt()
        l,r,s = rms(d,2.5e-5),rms(v,2.e-6),rms(pilot,2.e-6)
        level = O.project(d,self.take)*f[...,None]
        velocity = O.project(v,self.take)*f[...,None]
        orient = (mu-.5*prob)*f
        h = torch.cat([prob,torch.log(20.*l),torch.log(r/l),torch.log(s/l),
                       s/l,r/l,torch.log(40.*r)],1)
        inp = torch.cat([level/l[:,None],level@self.moment[0],velocity/r[:,None],
                         self.mask.expand(len(x),-1,-1),h[:,None].expand(-1,4,-1),
                         5.*orient[:,:,None]],2)
        return inp,velocity@self.moment[1],f

    def restore(self,v,f):
        index = self.undo.unsqueeze(0).expand(len(v),-1,-1)
        return torch.gather(v,2,index)*f[...,None]


class Bank(nn.Module):
    def __init__(self,d,k=384,bias=True):
        super().__init__()
        self.bias = bias
        self.z = nn.Linear(84,k,bias=False)
        self.w = nn.Sequential(nn.Linear(d,k*2),nn.SiLU(),nn.Linear(k*2,k*2))
        self.u = nn.Linear(k,160,bias=False)
        if self.bias:
            self.b = nn.Sequential(nn.Linear(d,512),nn.SiLU(),nn.Linear(512,160))

    def forward(self,h,v):
        a,b = self.w(h).chunk(2,-1)
        z = self.u(self.z(v)*(a+.25)*b.sigmoid())
        return z + self.b(h) if self.bias else z

class Observer(nn.Module):
    def __init__(self,kind,mode,w):
        super().__init__()
        assert kind in KINDS
        self.kind = kind
        self.rho = {"Sharp":.97,"Mild":.5,"One":.75}.get(kind,.875)
        self.stop = kind not in ("Joint","Target","TargetCold","Mean","Forecast")
        self.relative = kind not in ("Absolute","Square","Forecast")
        weights = (1.,0.,0.) if kind == "Exchange" else (.8,.15,.05)
        if kind in ("Uniform","Joint","Target","TargetCold"):
            weights = (1./3,)*3
        self.register_buffer("swap",torch.tensor(S.exchange(weights),dtype=torch.float32))
        self.register_buffer("core",torch.from_numpy(I.CORE.copy()))
        d = 320
        self.view = Site(mode,w,d)
        self.field = Bank(d)
        self.probe = nn.Sequential(nn.Linear(d+96,224),nn.SiLU(),nn.Linear(224,9))
        self.extra = kind not in ("Mean","Target","TargetCold")
        if self.extra:
            sep = kind not in ("Repeat","Joint","Forecast")
            self.separate = sep
            if sep:
                self.encoder = nn.Sequential(nn.Linear(344,224),C.Unit(224),C.Unit(224),
                                              nn.Linear(224,d),nn.LayerNorm(d))
                self.link = nn.Linear(d,d,bias=False)
            self.correction = Bank(d,256,bias=kind=="Free")
            if kind not in ("Separate","Free","Detached","Joint"):
                self.path = Path(d,kind)
            if kind=="Value":
                self.value = nn.Sequential(nn.Linear(d+48,192),nn.SiLU(),nn.Linear(192,1))

    def parts(self,x):
        z,v,f = self.view.features(x,self.kind=="Blind")
        h = self.view.encoder(z)
        views = self.view.restore(self.field(h,v),f)
        m = views.mean(1)
        feature = h.detach().mean(1)
        if self.extra:
            u = h.detach() if self.stop else h
            if self.separate:
                u = self.encoder(z)+.55*self.link(u)
            motion = z[:,:,:84] if self.kind == "NoMotion" else v
            a = self.correction(u,motion)
            if hasattr(self,"path"):
                a = self.path(a,u)
            g = self.view.restore(a,f).mean(1)
            feature = .5*(feature+u.detach().mean(1))
        else:
            g = m*0.
        return m,g,views,feature

    def answer(self,x):
        m,g,views,h = self.parts(x)
        s = views.detach().index_select(2,self.core)
        current = m.detach().index_select(1,self.core)
        delta = g.detach().index_select(1,self.core)
        disp = (s-current[:,None]).square().mean(1)
        gate = None
        if self.kind == "Value":
            a = self.value(torch.cat([h,current,delta,disp],1))
            gate = a.sigmoid()
        p = m+(g if gate is None else g*gate.detach())
        y = p.detach().index_select(1,self.core)
        u = torch.cat((h,current,delta,disp,delta.abs(),y,y.abs()),1)
        prob = self.probe(u)
        return p,prob,m,g,views,gate

    def forward(self,x):
        p,prob,m,g,views,gate = self.answer(x)
        if gate is None:
            gate = p[:,:1]*0.+1.
        q = torch.cat((prob,m,g,views.flatten(1),gate),1)
        return p,q

    def variants(self,x):
        p,q,m,g,views,gate = self.answer(x)
        return {"base":m,"half":m+.5*g,"double":m+2.*g}


def paired(p,y,core):
    # Same normalized first, second, and interaction score weights
    # as Lift.Pure. The power in the denominator is training-only.
    def relative(e,r):
        def power(z):
            return C.contrast(z)[:,1:].reshape(3,-1,3,z.shape[1]).square().mean((1,3))
        return power(e)/power(r).clamp_min(.0001 if e.shape[1]==16 else .0002)
    a = relative((p-y).index_select(1,core), y.index_select(1,core))
    return (a+.22*relative(p-y,y)).mean()


def confidence(p,y,s,net):
    c = net.core
    a,b = p.detach().index_select(1,c),y.index_select(1,c)
    truth = C.score_terms(a,b)
    ok = nn.functional.binary_cross_entropy_with_logits(s[:,:5],truth[:,:5])
    err = nn.functional.smooth_l1_loss(s[:,5],truth[:,5])
    u,t = C.contrast(a)[:,1:],C.contrast(b)[:,1:]
    event = (u-t).square().mean(2)<t.square().mean(2)
    v = nn.functional.binary_cross_entropy_with_logits(
        s[:,6:9].reshape(-1,4,3),event[:,None].expand(-1,4,-1).float())
    return .14*ok+.035*err+.045*v


def objective(p,y,q,net):
    k = net.kind
    s,m,g,views,gate = q.split((9,160,160,640,1),1)
    c = net.core
    b = m-y
    v = views.reshape(-1,4,160)
    # The mean observer never receives gradients from the auxiliary
    # observer in the disconnected versions, apart from shared global
    # optimizer clipping. Supervision of the head is always detached.
    def ordinary(e):
        rmse = (e.index_select(1,c).square().mean(1)+.001).sqrt().mean()
        return rmse+.19*e.square().mean()
    field = ordinary(b)
    if k=="Square":
        field = b.index_select(1,c).square().mean()+.19*b.square().mean()
    view = ((v-y[:,None]).square().mean(-1)+.003).sqrt().mean()
    base = field+.1*view+confidence(p,y,s,net)
    if not net.extra:
        return base + (0. if k=="Mean" else (.24 if k=="TargetCold" else .115)*paired(p,y,c))
    m0 = m.detach()
    if k in ("Joint","Forecast"):
        return .5*field+.5*ordinary(p-y)+.115*paired(p,y,c)+.1*view+confidence(p,y,s,net)
    # The fitted response to changing the training start at fixed
    # latent state is part of the residual target. Never feed it as x.
    rho = net.rho
    delta = g*0. if k=="One" else g
    ref = S.bellman(m0,delta.detach(),y,net.swap,rho,
                    centered=k not in ("Detached","Centered","Absolute"))
    loss = S.loss(g-ref,c,ref,normalize=net.relative)
    coef = .12 if net.relative else .48
    res = base+coef*loss
    if k=="Value":
        # Label: reduction of deployed error at full gain relative to
        # no correction, with a smoothness/stability regularizer.
        diff = (m0-y+g.detach()*gate).index_select(1,c)
        res = res+.25*diff.square().mean()
    if k in ("Balance","Mix","Separate","NoPhase","NoBand","Static","Wrong",
             "Blind","NoMotion"):
        # A direct contrast moment sharpens dependence on weak
        # perturbations while leaving the center observer untouched.
        res = res + (.05 if k=="Balance" else .135)*paired(m0+g,y,c)
    return res


def build(mode,kind,data):
    if kind.startswith("Observer."):
        kind = kind.split(".")[1]
    w = L.calibrate(data,mode) if data is not None else torch.zeros(2,84,84)
    return Observer(kind,mode,w),objective


def check():
    torch.set_num_threads(1)
    for mode in T.MODES:
        T.S.check(mode,KINDS,build)


if __name__ == "__main__":
    check()
