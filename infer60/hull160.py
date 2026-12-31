"""Target-specific, convex-set robust correction and expensive matched controls."""
import numpy as np,torch
from . import scale159 as z,layout74 as l,batch141 as b, generator81 as gen
from .design80 import ctr,rms,dot

EPS=1.e-26
MAIN="Lens160"
STATS=("mass","train","held","now","lag","agreement","forced","accepted","scale","clearance","projection",
       "relative","condition","spatial_shape","signed","rescue","source","delay","radius","energy","confidence")
OPTIONS=(MAIN,"Anchor160","Proposed160","Ungated160","NoGuard160","NoClock160","PriorOnly160",
         "Sign160","Strong160","Plain160","Cert160","Soft160","H53Head160","Direct160","Recent160",
         "Unconditional160","NoState160","Param160","Constant160","Mix160","Median160","Pure160","Union160")
ALL=OPTIONS+tuple("Scale_"+k for k in z.NAMES)
KERNEL=("Smooth","Heavy","Aniso","Wiener","LocalAxis","NoHistory","Long","OnlyPast","Shift","Matern","Wide")
CLASSIC=("AKR","Kriging","Trace","Zero")


def fixed(prior,bank,g):
    smooth,axis,aniso=[bank[:,20:,b.kr.NAMES.index(k)]for k in ("Smooth","LocalAxis","Aniso")]
    return (.23*prior[:,20:]+.43*smooth+.34*aniso if g==14 else
            .2*prior[:,20:]+.36*axis+.44*aniso)


def anchors(h,q,g,prior,tr,bank):
    # Paid translated histories, with no use of a withheld corner when
    # the corresponding kernel extrapolation was computed.
    x,y=l.gather(h,g)
    query=torch.cat((x[:,:,0],q),1)
    mid,inc=gen.packet(query,g)
    prv=query[:,:,9:18].double()-query[:,:,:9].double()
    mag=(rms(ctr(inc))+.026*rms(ctr(prv))+.012*rms(inc)).clamp_min(EPS)
    def profile(m):
        u=ctr(m)
        w=torch.fft.rfft(u.contiguous(),dim=-1).abs()
        return w[...,1:]/rms(w[...,1:]).clamp_min(EPS)[...,None]
    c=torch.cat([profile(inc),profile(mid)*.6,profile(prv)*.45],-1)
    dist=(c[:,20:,None]-c[:,None,:20]).square().mean(-1)
    lag=mag[:,20:,None].log()-mag[:,None,:20].log()
    weight=(-2.8*dist-.15*lag.abs()).softmax(-1)
    weight=.023+.54*weight
    raw=ctr(torch.cat((prior[:,:,None],bank[:,:,[b.kr.NAMES.index(k)for k in KERNEL]],
                tr[:,:,[b.CLASSES.index(k)for k in CLASSIC]].double()),2))
    # Each rule is scored on the target scale and stabilized against
    # a few spikes. Renormalize only by observed exterior measurements.
    target=ctr(y)/mag[:,:20,None]
    pred=raw[:,:20]/mag[:,:20,None,None]
    error=rms(pred-target[:,:,None])
    norm=rms(target)
    denom=(weight@norm[...,None]).clamp_min(1.e-22)
    cost=(weight@error)/denom
    cost=cost.clamp(0.,5.)
    # The spatial prior is independent of the panel and decoder slot.
    p=cost.new_tensor([2.8,2.9,.9,2.2,1.3,1.4,1.,.8,.24,.9,.3,1.,.42,.42,.18,.22] if g==14 else
                  [1.2,1.3,.8,2.6,.5,2.7,1.4,.55,.12,.9,.35,.9,.3,.3,.1,.15])
    support=torch.exp(-.18*lag.abs()-dist).mean(-1)
    t=(7.+12.*support)
    def blend(v):return ctr((v.softmax(-1)[...,None]*raw[:,20:]).sum(2))
    adapted=blend(p.log()-t[...,None]*cost)
    simple=blend(p.log()-16.*cost)
    pure=blend(p.log()-0.*cost)
    fixed0=fixed(prior,bank,g)
    return adapted,simple,pure,fixed0,mag[:,20:],cost


def direction(x,anchor,rho,keep,steps=32):
    # The projection of zero onto the convex hull of centered proposals
    # is approximated by exact-line-search Frank-Wolfe. Every iterate
    # supplies a posterior-independent lower support in its own direction.
    d=x-anchor[:,:,None]
    size=rms(d)
    scale=size.masked_fill(~keep,0.).amax(-1).clamp_min(EPS)
    u=d/scale[...,None,None]
    d0=(u*keep[...,None]).sum(2)/keep.sum(-1,True)
    a=d0
    for i in range(steps):
        s=dot(u,a[:,:,None]).masked_fill(~keep,torch.inf)
        idx=s.argmin(-1)
        b0=z.m.select(u,idx)
        v=b0-a
        t=(-dot(a,v)/dot(v,v).clamp_min(1.e-27)).clamp(0.,1.)
        a=a+t[...,None]*v
    norm=rms(a)
    unit=a/norm.clamp_min(1.e-25)[...,None]
    foot=dot(u,unit[:,:,None]).masked_fill(~keep,torch.inf).amin(-1)*scale
    width=(foot-rho).clamp_min(0.)
    point=anchor+unit*width[...,None]
    return point,foot,norm*scale,width


def estimate(h,q,g,prior,tr,bank,pred,t):
    adapted,simple,pure,fix,size,cost=anchors(h,q,g,prior,tr,bank)
    base=.56*adapted+.44*fix
    aux,measure=z.combine(pred,t,fix,prior[:,20:],g)
    U=pred.flatten(2,3)
    stat=t.flatten(2,3)
    fit,held,now,_,peak,amp,cond,risk,delay,a0,a1,gamma,scale,level,_,_,lag=stat.unbind(-1)
    # Reuse the multiscale diagnostics but evaluate the additional
    # agreement required by the robust response criterion.
    first=(.18*(fit+.0002).log()+.24*(held+.0003).log())
    second=(.42*(now+.0004).log()+.16*(lag+.003).log())
    loss=first+second+.07*torch.log1p(risk.clamp_max(100.))+.22*(amp-2.5).clamp(0.,3.)
    w=(-6.*loss).softmax(-1)
    def avg(z):return (w*z).sum(2)
    def weighted(x):return ctr((w[...,None]*x).sum(2))
    def vote(k):return weighted(U[:,:,:,k])
    def gate(x,scale):return 1./(1.+(x/scale).pow(4))
    # A second prediction clock is used solely inside the diagnostic.
    p0,p1,p2,p3=(avg(y)for y in (fit,held,now,lag))
    tail=(p2+.12*p3)/(.012+p1)
    P=vote(0)
    spread=avg(rms(U[:,:,:,0]-P[:,:,None]))/(rms(P)+.08*size).clamp_min(EPS)
    active=gate(p0,.25)*gate(p1,.33)*gate(p2,.45)*gate(p3,.45)*gate(spread,.58)
    chosen=loss.amin(-1,True)
    keep=loss<=chosen+.52
    # Radius is an external score, not a guaranteed probability region.
    rho=(.32*p2+.18*p3+.1*p1).clamp_max(3.)*(rms(P)+.035*size)
    point,foot,distance,width=direction(U[:,:,:,0],base,rho,keep)
    def mix(w,target,reference=base):return ctr(reference+w[...,None]*(target-reference))
    rescue=gate(tail,16.)
    adj=active*(.64+.36*rescue)
    main=mix(adj,.60*P+.40*point)
    cmp=mix(adj,P)
    only=mix(adj,point)
    uncorrected=base
    hard=z.m.select(U[:,:,:,0],loss.argmin(-1))
    wd=gate(p1,.33)*gate(p2,.45)*gate(p0,.25)
    pm=weighted(.5*U[:,:,:,0]+.5*U[:,:,:,4])
    equal=ctr(U[:,:,:,0].mean(2))
    consensus=direction(U[:,:,:,0],base,rho,torch.ones_like(keep),12)[0]
    options=[main,uncorrected,cmp,P,mix(wd,P),mix(gate(p1,.33)*gate(p0,.25),P),
             pure,mix(adj,-P),mix(adj,hard),simple,only,mix(active,P),
             mix(adj,P,prior[:,20:]),mix(adj,P,adapted),mix(adj,P,fix),equal,mix(adj,vote(1)),
             mix(adj,vote(2)),mix(adj,equal),mix(adj,pm),mix(adj,vote(4)),adapted,mix(adj,consensus)]
    out=ctr(torch.cat((torch.stack(options,2),aux),2))
    energy=(rms(P)/size.clamp_min(EPS)).clamp_max(1.e8)
    diag=torch.stack((w.amax(-1),p0,p1,p2,p3,spread,wd,adj,size,foot,distance,width,avg(cond),
                    rms(base),rms(main-base),rescue,keep.double().sum(-1),avg(delay),rho,energy,avg(peak)),-1)
    assert out.shape==(*q.shape[:2],len(ALL),16)and diag.shape==(*q.shape[:2],len(STATS))
    assert torch.isfinite(out).all()and torch.isfinite(diag).all()
    return out,diag
