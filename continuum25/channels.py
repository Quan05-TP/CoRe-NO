"""Conditional transfer of perturbations along hidden strips.

A transverse channel carries a complex amplitude. Two facing exterior
regions seed the first pair of hidden faces. Context-dependent complex
multipliers transport them to the next pair and gated rotations between
adjacent channels exchange energy. The transition has operator norm
at most one, conditional on the 75 readings and in latent coordinates.
The encoder and the injections need not be contractions.
"""
import torch
import numpy as np
from torch import nn
from .intake import CORE


def basis():
    # Natural shape [depth, wall, transverse wave number, time].
    c=np.cos(np.pi*(np.arange(4)[:,None]+.5)*np.arange(4)[None]/4)
    c/=np.linalg.norm(c,axis=0)
    h=np.eye(160).reshape(160,4,4,10)
    v=np.stack((h[...,:5],h[...,5:][...,::-1]),-1)
    u=v.transpose(0,3,4,1,2)@c
    b=u.reshape(160,-1)
    np.testing.assert_allclose(b@b.T,np.eye(160),atol=1.e-12)
    return b


def multiply(a,b):
    # Real representation, last dimension is [cosine,sine].
    x,y=a.unbind(-1)
    c,s=b.unbind(-1)
    return torch.stack((x*c-y*s,y*c+x*s),-1)


def mixing(z,r):
    # Givens rotation on two neighboring transverse bands per site.
    a,b=z.reshape(*z.shape[:-2],-1,2,2).unbind(-2)
    c,s=r.unbind(-1)
    u,v=c.unsqueeze(-1),s.unsqueeze(-1)
    return torch.stack((u*a-v*b,v*a+u*b),-2).flatten(-3,-2)


def phase(x):
    # Normalized (1,u) composed with itself. No branch singularity.
    v=x*x
    return torch.stack(((1.-v)/(1.+v),2.*x/(1.+v)),-1)


class Unit(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.f=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.SiLU(),nn.Linear(2*d,d))
    def forward(self,x):
        return x+.5*self.f(x)


class Transfer(nn.Module):
    def __init__(self,scheme="Coherent",d=384,width=64,blocks=4):
        super().__init__()
        self.scheme=scheme
        self.w=width
        self.trunk=nn.Sequential(nn.Linear(160,d),*(Unit(d)for _ in range(blocks)),nn.LayerNorm(d))
        # 5 depth steps. 2 orientation coordinates are encoded inside
        # the w channels along with several transverse scales.
        self.coeff=nn.Linear(d,5*width*4+5*width//2)
        self.out=nn.Linear(2*width,32)
        self.probe=nn.Sequential(nn.Linear(d+32,128),nn.SiLU(),nn.Linear(128,6))
        self.register_buffer("basis",torch.from_numpy(basis().T.copy()).float())
        self.register_buffer("core",torch.from_numpy(CORE.copy()))
        self.register_buffer("order",torch.tensor([4,2,0,3,1]))

    def move(self,r):
        w=self.w
        q=r[:,:20*w].reshape(-1,5,w,4)
        mx=r[:,20*w:].reshape(-1,5,w//2)
        inject=q[...,:2]
        polar=phase(q[...,2])
        damp=torch.sigmoid(q[...,3]+1.25)[...,None]
        coupling=phase(mx*.5)
        plan=self.scheme
        if plan=="NoPhase":
            polar=phase(q[...,2]*0.)
        if plan=="NoMix":
            coupling=phase(mx*0.)
        if plan=="Scramble":
            polar=polar.index_select(1,self.order)
        if plan=="Independent":
            damp=damp*0.
        if plan=="Reverse":
            inject=inject.flip(1)
        u=inject[:,0]
        result=[u]
        for a in range(1,5):
            s=multiply(u,polar[:,a])*damp[:,a]
            # Alternate which bands can exchange energy.
            if a%2==0:
                s=s.roll(1,1)
            z=mixing(s,coupling[:,a])
            if a%2==0:
                z=z.roll(-1,1)
            u=inject[:,a]+z
            result.append(u)
        v=torch.stack(result,1)
        if plan=="Reverse":
            v=v.flip(1)
        p=self.out(v.flatten(2))
        return p.flatten(1).float()@self.basis

    def forward(self,x):
        s=self.trunk(x)
        y=self.move(self.coeff(s).float())
        z=y.index_select(-1,self.core).detach()
        score=self.probe(torch.cat((s.detach().float(),z,z.abs()),1)).float()
        return y,score


class Direct(Transfer):
    def __init__(self,scheme="Dense",d=384,width=64,blocks=4):
        super().__init__(scheme,d,width,blocks)
        del self.out
        self.read=nn.Sequential(nn.SiLU(),nn.Linear(5*width*4+5*width//2,160))
    def move(self,r):
        return self.read(r).float()

def prepare(x):
    # Remove the absolute offset on every query. This also removes an
    # easy cue for classifying pressure versus a transported scalar.
    t=x[:,:8]-x[:,8:16]
    a=x.mean(1,keepdim=True)
    h=x-a
    s=(h.square().mean(1,keepdim=True)+.000025).sqrt()
    u=(t.square().mean(1,keepdim=True)+.000001).sqrt()
    return torch.cat((h/s,10.*h,t/u,torch.log(20.*s),torch.log(u/s)),1)


def contrast(q):
    # Hadamard components, normalized as means of the two signs.
    a,b,c,d=q.reshape(-1,4,q.shape[-1]).unbind(1)
    return torch.stack((a+b+c+d,b+d-a-c,a+b-c-d,b+c-a-d),1)*.25


def score_terms(p,t):
    e=(t-p.detach()).square().mean(1)
    s=t.square().mean(1)
    ok=(e<s).float()
    e2=(t-p.detach()).reshape(-1,4,4).square()
    s2=t.reshape(-1,4,4).square()
    group=lambda a:a.view(-1,2,2,2,2).sum((2,4)).flatten(1)
    good=(group(e2)<group(s2)).float()
    return torch.cat((ok[:,None],good,torch.log(e[:,None]+1.e-6)),1)


def objective(p,y,q,net,pair=True,coefficient=.24):
    # Strip [N,4 frames,4 positions,10 distances] in 0.025 units.
    c=net.core
    a,b=p.index_select(1,c),y.index_select(1,c)
    u=p-y
    v=a-b
    # Smooth approximation to mean absolute Euclidean error.
    main=(v.square().mean(1)+.001).sqrt().mean()
    h=contrast(v)
    r=contrast(u)
    acc=(h.square().mean(2)+.0001).sqrt()
    local=(r.square().mean(2)+.0001).sqrt()
    w=(acc[:,1]+acc[:,2]+2.*acc[:,3]+local[:,1]+local[:,3]).mean()
    diff=.19*u.square().mean()
    extra=coefficient*w if pair else 0.*w
    truth=score_terms(a.detach(),b)
    prob=nn.functional.binary_cross_entropy_with_logits(q[:,:5],truth[:,:5])
    unc=nn.functional.smooth_l1_loss(q[:,5],truth[:,5])
    return main+diff+extra+.14*prob+.035*unc


def fit_test():
    torch.manual_seed(92812)
    torch.set_num_threads(1)
    for v in ("Independent","Coherent","Scramble","NoMix","NoPhase","Reverse","Dense"):
        net=(Direct if v=="Dense"else Transfer)(v,d=64,width=16,blocks=2)
        opt=torch.optim.AdamW(net.parameters(),.002)
        x=prepare(torch.randn(16,75))
        y=torch.randn(16,160)
        for j in range(5):
            opt.zero_grad(set_to_none=True)
            p,q=net(x)
            val=objective(p,y,q,net)
            val.backward()
            opt.step()
        if not torch.isfinite(val):
            raise ArithmeticError("gradient")
        p,q=net(x)
        a,b=net(x[:1])
        torch.testing.assert_close(p[:1],a,atol=2.e-6,rtol=1.e-5)
        torch.testing.assert_close(q[:1],b,atol=2.e-6,rtol=1.e-5)
    s=torch.randn(19,8,2)
    t=mixing(multiply(s,phase(torch.randn(19,8))),phase(torch.randn(19,4)))
    torch.testing.assert_close(s.square().sum((1,2)),t.square().sum((1,2)))
    print("passed transition, mixed bands, optimization, singleton",flush=True)


if __name__=="__main__":
    fit_test()
