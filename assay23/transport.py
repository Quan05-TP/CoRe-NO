"""Use the difference between a predicted and a measured boundary trace.

For a prefix U and an incoming packet V, read the same signed interior
increment in four ways (no inputs appear from other episodes):
    h(U), h(U) + K(U) (V-m(U)), and their even-curvature correction.
The action may be evaluated with no packet, or with an independently
shuffled/attenuated innovation operator as a computational control.
Nothing can revise the transfer map after the packet is seen.
"""
import numpy as np
import torch
from torch import nn
from observatory.h22 import bank, sector, reveals, balance
from observatory.h15 import operator
from observatory.h15.source import norm, rms

RULES = ("Predict", "Transport", "Curved", "Scramble", "Stationary",
         "Full", "NoLaw", "NoRate", "Inferred", "NoOffset")


def split(mode):
    plan, _ = bank.geometry(mode)
    time = plan[:, 2]
    pre = np.flatnonzero(time < 0)
    post = np.flatnonzero(time == 0)
    last = np.array([np.flatnonzero(np.all(plan == v - [0,0,1], axis=1))[0]
                     for v in plan[post]])
    if set(pre) & set(post) or len(pre)+len(post) != 75 or len(post) not in (16,20):
        raise ValueError("observation split")
    return pre, post, last


def orientation(mode):
    # On the last frame, fill unavailable sensors with zeros in each
    # transformed view. No unobserved feature can affect the packet.
    plan, _ = bank.geometry(mode)
    m, _, _ = sector.action(plan)
    post = split(mode)[1]
    out = m[:, :, post]
    return out[:, out.abs().sum((0,2)) > 0].contiguous()


@torch.no_grad()
def geometry(mode, fit):
    """Causal linear reference. Every regression uses the training fold."""
    pre, post, last = split(mode)
    x0 = fit[0][0]
    eye = torch.eye(75, device=x0.device, dtype=torch.float64)
    H = eye[:,pre]
    H = H - H.mean(1,keepdim=True)
    G = eye[:,post] - eye[:,last]
    gram = eye.new_zeros(75,75)
    for x, _ in fit:
        u, _ = norm(x.double()[:, pre])
        diff = x.double() - x.double()[:,pre].mean(1,keepdim=True)
        scale = rms(diff[:,pre])
        a = (diff / scale).clamp(-9,9)
        gram.addmm_(a.T,a,alpha=1./(len(fit)*len(a)))
    C = gram + .008 * eye
    slope = torch.linalg.solve(H.T@C@H + torch.ones_like(H.T@H)/len(pre), H.T@C@G)
    op = H@slope
    residual = G-op
    s = (residual.T@C@residual).diagonal().mean().clamp_min(.0001).sqrt()
    # A centered conditional mean over the whole grid is used solely to
    # form prefix features. This does not reveal actual later readings.
    complete = eye.clone()
    complete[:,post] = eye[:,last] + op
    complete[post,:] = 0.
    transfer = orientation(mode)
    return dict(pre=eye.new_tensor(pre,dtype=torch.long),
                post=eye.new_tensor(post,dtype=torch.long),
                last=eye.new_tensor(last,dtype=torch.long), complete=complete.float(),
                maplast=transfer, scale_ref=s.float())


def prefix(x,m):
    """Invariant to all current inputs, including NaN and extreme values."""
    seen = x.index_select(1,m.pre)
    v,s = norm(seen)
    # Matrix indexing avoids multiplying absent readings by zero.
    bridge = v @ m.complete.index_select(0,m.pre)
    old, t = norm(bridge)
    approx = (bridge.index_select(1,m.post)-bridge.index_select(1,m.last))/t
    return old, s*t, approx


def packet(x,m):
    before, s, delta = prefix(x,m)
    real = x.index_select(1,m.post)-x.index_select(1,m.last)
    return before,s,delta,real/s


def deorient(x,order,sign,p):
    v=x.gather(2,order.expand(len(x),-1,-1))*sign[None,:,None]
    a,b=v[:,:8].mean(1),v[:,8:].mean(1)
    return torch.lerp(a,b,p)


class Receiver(sector.Model):
    """Conditional linear and quadratic operators over the latest packet.

    The responses are signed fields. The two corrections are linear
    maps on the observed innovation and its centered quadratic lift.
    """
    def __init__(self,mode,data,kind="Transport",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,data["fit"],"Sector",h,k,depth)
        self.variant=kind
        self.mode=mode
        operator.register(self,geometry(mode,data["fit"]))
        del self.map
        n=self.maplast.shape[1]
        self.k=k
        self.base=nn.Linear(4*h,500)
        self.base.weight.data.mul_(.12)
        self.base.bias.data.zero_()
        self.local=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,n+4*k))
        self.local[-1].weight.data.mul_(.19)
        self.local[-1].bias.data.zero_()
        self.vectors=nn.Linear(n,2*k,bias=False)
        self.vectors.weight.data.mul_(1.33)
        self.readout=nn.Linear(2*k,500,bias=False)
        self.readout.weight.data.mul_(.11)
        self.scale=nn.Parameter(torch.ones(2*k))
        self.offset=nn.Linear(2*k,500,bias=False)
        self.offset.weight.data.mul_(.06)
        # All interventions below use the observed packet only.
        order=np.random.default_rng(148511).permutation(len(self.post))
        self.register_buffer("shuffle",torch.as_tensor(order,dtype=torch.long))

    def basis(self,x):
        # Prefix only. All scalar gains and gates are fixed here.
        z,scale,d=prefix(x,self)
        if self.variant=="Full":z,scale=norm(x)
        u,info,rate=self.coordinates(z)
        p,a,b=self.routing(info)
        h=sector.lifted(u,2.*a)
        for layer in self.layers:h=torch.cat([layer(h[:,:8]),layer(h[:,8:])],1)
        f=deorient(self.base(balance.lift(h,b)),self.order,self.sign,p)
        post,gain,mode=self.local(h).split([self.maplast.shape[1],2*self.k,2*self.k],-1)
        g=post[:,:,None,:]@self.maplast
        g=g.squeeze(2)
        residual=torch.lerp(g[:,:8].mean(1),g[:,8:].mean(1),p)
        if self.variant=="NoRate":rate=rate*0.+self.scale_ref
        expected=d+rate*residual
        if self.variant=="Inferred":expected=d
        if self.variant=="NoOffset":expected=d*0.
        if self.variant=="Stationary":
            gain=gain*0.
            mode=mode*0.
        return f,expected,gain,mode,scale,rate,p

    def correction(self,v,gain,mode,p):
        if self.variant=="Scramble":v=v.index_select(1,self.shuffle)
        # Fixed low rank input and output maps. Nonlinear dependence
        # on U enters through the mode-specific gains and parity.
        views=v@self.maplast.flatten(0,1).T
        taps=self.vectors(views.view(len(v),12,-1))
        alpha=self.scale+gain
        j=self.readout(alpha*taps)
        # odd and even parts can be reversed independently
        if self.variant=="Curved":
            j=j+self.offset(mode*(taps.square()-1.))
        return deorient(j,self.order,self.sign,p)

    def actions(self,z):
        base,mean,gain,mode,scale,rate,p=self.basis(z)
        y=z.index_select(1,self.post)-z.index_select(1,self.last)
        e=y/scale-mean
        v=e/(rate+.0007)
        q=self.correction(v,gain,mode,p)
        u=scale*rate
        old=base*u
        revision=u*q
        if self.variant in ("Predict","Full"):revision=revision*0.
        return old,revision,e*scale,mean*scale,u

    def read(self,z):
        a,b,*_=self.actions(z)
        return a+b


def loss(model,z,y,n):
    early,change,residual,mean,scale=model.actions(z)
    speed=rms(z[:,:8]-z[:,8:16])
    def risk(f):
        main=reveals.joint_error(f[:,model.central],y[:,:16],speed)
        a=f[-n:].reshape(n,5,100)
        t=y[-n:,16:516].reshape(n,5,100)
        sz=speed[-n:,None]
        return main+.29*reveals.joint_error(a,t,sz)+.0725*reveals.joint_error(
            a[:,2:]-a[:,1:-1],t[:,2:]-t[:,1:-1],sz)
    total=risk(early+change)
    if model.variant=="Full":return total
    q=(rms(residual)/(.19+rms(mean.detach()+residual.detach()))).mean()
    if model.variant=="NoLaw":return total
    return total+.24*risk(early)+.12*q
