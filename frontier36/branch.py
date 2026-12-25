"""A finite conditional distribution on exterior and hidden changes.

Withhold the eight newest inner-edge samples. A history predicts a
distribution on joint continuations. Only the exterior likelihood
changes its weights at test time. The same modal amplitudes generate
both parts of each continuation. The conditional median, rather than
a single MAP trajectory, acts on the center. Controlled alternatives
release the shared map, the update, and the probability constraints.
"""
import math
import torch
from torch import nn
from reach33 import innovation as I
from relay35 import chain,dispersion as D,losses,jets,martingale as M


TYPES=("Branch","BranchFast","BranchWide","BranchDirect","BranchPrior",
       "BranchFull","BranchFree","BranchMix","BranchNoScore","BranchDecouple",
       "BranchNoTail","BranchShift","BranchReverse","BranchFrozen","BranchNoFlow",
       "BranchMean","BranchSparse","BranchNoPhase","BranchResidual","BranchFlat",
       "BranchTrim","BranchSharp","BranchExtra","BranchCoupled")
PILOT=("Branch","BranchDirect","BranchPrior","BranchFull","BranchFree","BranchMix",
       "BranchFast","BranchNoScore","BranchNoTail","BranchShift","BranchReverse",
       "BranchFrozen","BranchDecouple","BranchNoFlow","BranchMean","BranchNoPhase",
       "BranchResidual","BranchFlat","BranchTrim","BranchSharp","BranchExtra",
       "BranchCoupled","BranchSparse","BranchWide")


def rule(logit,score):
    prior=logit.log_softmax(-1)
    norm=(prior+score).logsumexp(-1,True)
    posterior=(prior+score-norm).exp()
    return posterior,-norm,prior.exp()


def median(coefs,radii,weight,init,loops,core):
    # Smooth distances fitted conditionally on each latent state.
    c=coefs.index_select(-1,core)
    u=init
    for _ in range(loops):
        p=(u.unsqueeze(-2)@c)
        r=((p-c).square().mean(-1)+radii.square()).clamp_min(.00001)
        q=weight*torch.rsqrt(r)
        u=q/q.sum(-1,True).clamp_min(1.e-9)
    return u


def align(links,perm,sign):
    return links.gather(2,perm[None].expand(len(links),-1,-1))*sign


class Reader(chain.Reader):
    def __init__(self,k,data=None,width=None,size=None,modes=None):
        assert k in TYPES
        w=width or (512 if k=="BranchWide"else 288 if k=="BranchFast"else 384)
        m=size or (4 if k=="BranchSparse"else 12 if k=="BranchWide"else 8)
        n=modes or (40 if k=="BranchFast"else 64)
        super().__init__("Cues",None,w)
        self.kind=k
        self.size=m
        self.modes=n
        self.enc=I.Encode(data,k=="BranchFull")
        self.jetread=nn.Linear(121,w,bias=False)
        self.register_buffer("jet",jets.derivative())
        self.register_buffer("pool",jets.pooling())
        from inverse29.generators import grid
        coord=torch.as_tensor(grid(chain.MODE),dtype=torch.float32)
        probe=coord[self.enc.probe[0].cpu()]
        assert (probe[:,2]==0.).all() and (probe[:,1].abs()==5.5).all()
        target=coord[75:235]
        if k=="BranchShift":
            target=target[torch.randperm(160,generator=torch.Generator().manual_seed(36821))]
        if k=="BranchReverse":target=target*target.new_tensor([1.,1.,-1.])
        self.register_buffer("nodes",torch.cat((probe,target)))
        v=D.directions(n)
        if k=="BranchFrozen":self.register_buffer("freq",v)
        else:self.freq=nn.Parameter(v)
        self.synthesis=nn.Linear(n*2,168,bias=False)
        self.law=nn.Linear(w,8+8+64+m*2)
        self.amplitudes=nn.Linear(w,m*2*n)
        self.register_buffer("below",torch.ones(8,8).tril(-1))
        self.after=k in ("BranchResidual","BranchDirect","BranchExtra","BranchMix","BranchWide")
        if self.after:
            self.response=nn.Sequential(nn.Linear(w+24,w),chain.channels.Unit(w),nn.LayerNorm(w),
                                     nn.Linear(w,w*2),nn.SiLU(),nn.Linear(w*2,160))

    def features(self,x):
        f,obs,sign,t=self.enc(x)
        a,b=(f[...,84:168]@self.basis).chunk(2,-1)
        a,b=a.index_select(-1,self.pair),b.index_select(-1,self.pair)
        r,s=chain.cross(a,b)
        lag=torch.cat([r,s,a*.27],2).clamp(-3.,3.)
        q=jets.constraints(f[...,:84]@self.jet,self.pool,"Travel")
        if self.kind=="BranchNoPhase":lag=lag*0.
        if self.kind=="BranchNoFlow":q=q*0.
        h=self.body(self.read(f)+.6*self.extra(lag)+.42*self.jetread(q))
        return h,obs,sign,t

    def joint(self,h):
        k=self.kind
        m=self.size
        n=self.modes
        a=self.amplitudes(h).reshape(len(h),4,m,2*n)
        wave=D.rotate(self.nodes,self.freq)*(n**-.5)
        free=self.synthesis.weight
        if k in ("BranchFree","BranchMix","BranchExtra"):matrix=free+wave*0.
        elif k=="BranchDecouple":matrix=torch.cat((free[:8],wave[8:]))
        elif k=="BranchCoupled":matrix=wave+.58*free
        else:matrix=wave+free*0.
        partner=a@matrix.T
        mean,sigma,L,logit,width=self.law(h).split((8,8,64,m,m),-1)
        diag=.03+nn.functional.softplus(sigma+.55)
        lower=L.reshape(len(h),4,8,8)*self.below
        if k=="BranchFlat":logit=0.*logit
        radius=.05+1.25*width.sigmoid()
        joint=partner-(logit.softmax(-1).unsqueeze(-2)@partner)
        return joint,mean,diag,lower,logit,radius

    def forward(self,x):
        k=self.kind
        h,obs,sign,t=self.features(x)
        source=self.out(h)
        joint,mean,diag,lower,logit,radius=self.joint(h)
        v,inside=joint.split((8,160),-1)
        eps=(obs-mean)
        def white(a):
            return a*diag.unsqueeze(-2)+(a@lower.transpose(-2,-1))
        z=white(eps.unsqueeze(-2))
        delta=z-white(v)
        score=-.5*delta.square().sum(-1)
        mass,nll,prior=rule(logit,score)
        nll=nll/8.-diag.log().mean(-1,True)
        # Normalization depends on the past, never on withheld readings.
        unit=t*40.
        def full(a):return align(a,self.enc.undo,sign)
        base=full(source).mean(1)*unit
        if k=="BranchSharp":mass=(logit+score*2.).softmax(-1)
        if k=="BranchPrior":mass=mass*0.+prior
        if k in ("BranchFull","BranchDirect"):mass=mass*0.+prior
        count=0 if k in ("BranchMean","BranchPrior","BranchFull","BranchDirect")else 2
        weights=median(inside,radius,mass,mass,count,self.core)
        post=weights-prior
        extra=(post.unsqueeze(-2)@inside).squeeze(-2)
        cond=source+extra
        if self.after:
            z0=4.*(.25*z.squeeze(-2)).tanh()
            recon=eps-(mass.unsqueeze(-2)@v).squeeze(-2)
            if k=="BranchDirect":recon=recon*0.
            latent=torch.cat((h,z0,z0.square(),recon),2)
            cond=cond+self.response(latent)
        att=full(cond)
        pred=att.mean(1)*unit
        gain=(mass*(mass.clamp_min(1.e-12).log()-prior.clamp_min(1.e-12).log())).sum(-1)
        return pred,(unit,base,att*unit[:,None],nll,inside,mass,radius,source,sign,gain)

def loss(p,y,q,net):
    k=net.kind
    unit,base,views,nll,inside,mass,radius,source,sign,gain=q
    ix=net.core
    relative=unit.clamp_min(.055)
    ref=(.01+M.rms(y)).rsqrt().clamp(.25,5.)
    if k=="BranchTrim":scale=1./(.33+unit)
    else:scale=.6*ref+.4/relative
    core=lambda v:v.index_select(-1,ix)
    cost=M.rms(core(p-y),.00002)+.28*M.rms(p-y,.00004)
    aux=M.rms(views-y[:,None],.0001).mean(1)
    start=M.rms(core(base-y),.00002)
    align_loss=(scale*(cost+.10*aux+.16*start)).mean()
    # The orientation maps are reflections, hence self-inverse.
    actual=align(y[:,None].expand(-1,4,-1),net.enc.undo,sign)
    target=core(actual/relative[:,None]-source)
    diff=target.unsqueeze(-2)-core(inside)
    err2=diff.square().mean(-1)
    logprob=mass.clamp_min(1.e-20).log()
    # A multivariate Student kernel permits rare impulses without
    # forcing the conditional mixture to fit Gaussian tails.
    logmix=logprob-16.*radius.log()-10.*torch.log1p(4.*err2/radius.square())
    cond=-logmix.logsumexp(-1).mean()/16.
    prior=.044*nll.mean()
    if k=="BranchNoScore":prior=prior*0.
    if k in ("BranchNoTail","BranchDirect","BranchFull"):cond=cond*0.
    return align_loss+prior+.044*cond


def check():
    from relay35 import source
    torch.manual_seed(360992)
    torch.set_num_threads(1)
    bank=source.make(None,None,None,None,"cpu",True)
    z=torch.cat([u[:1].flatten(0,1) for u in bank])
    x,y=z[:,:75],z[:,75:]*40.
    for k in TYPES:
        m=Reader(k,bank,width=64,size=5,modes=11)
        p,q=m(x)
        obj=loss(p,y,q,m)
        assert torch.isfinite(obj)
        obj.backward()
        for name,u in m.named_parameters():
            assert u.grad is not None and torch.isfinite(u.grad).all(),(k,name)
        with torch.no_grad():
            perm=m.enc.undo
            assert torch.equal(perm.gather(1,perm),torch.arange(160).expand_as(perm))
            changed=x.clone()
            changed[:,m.enc.probe[0]]+=.067
            p2,a=m(changed)
            if k!="BranchFull":
                for j in (0,1,4,6,7,8):
                    torch.testing.assert_close(a[j],q[j],atol=0.,rtol=0.)
            if k=="BranchPrior":torch.testing.assert_close(p,p2,atol=1.e-6,rtol=1.e-6)
            if k=="Branch":
                assert (a[5]-q[5]).abs().amax()>.001
                assert (p-p2).abs().amax()>1.e-5
            assert q[-1].min()>-1.e-4
            torch.testing.assert_close(q[5].sum(-1),torch.ones_like(q[5][:,:,0]),atol=3.e-6,rtol=1.e-5)
            v=Reader(k,None,64,5,11)
            v.load_state_dict(m.state_dict(),strict=True)
            torch.testing.assert_close(v(x[:1])[0],p[:1],atol=2.e-5,rtol=.001)
    print("conditional checks",len(TYPES))
