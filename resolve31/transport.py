"""Condition the risk on propagation estimated on disjoint sensor rows."""
import torch
from . import transfer as U, potential as P
from escape30.laws import rms,bound,cosine
from inverse29.stage import subset,joined


def parts(fields,h,r,style):
    feat,frame,periodic,aperture,opts=U.derive(fields,h,"Adaptive")
    adv=bound(r[:,:16]/h[0][:,:1],frame.new_tensor(3.))
    score=r[:,16:]
    scale=h[0][:,2:3]
    g=(11.*(.34-scale)).sigmoid()
    power=score[:,:1]
    confidence=score[:,1:2]
    skill=score[:,5:6]
    density=score[:,[0,2,3,4,5,6,7,10,11,12,13,14]]
    w=feat.new_tensor([1.6,.48,.0,.66,.53,.47,.4,.38,.38,.23,.09,.53])
    extra=torch.cat([density*w,confidence*.61,cosine(adv,frame[:,0])*.71,
                     cosine(adv,frame[:,1])*.39,(rms(adv)*3.).asinh()*.72],1)
    if style=="NoReach":extra=extra*0.
    if style=="Law":extra=extra*1.8
    if style=="Minimal":feat=feat[:,:12]
    feat=torch.cat([feat,g*extra],1)
    if style!="NoTransport":
        frame=frame.clone()
        frame[:,4]=g*adv
    lam=1.+(.24-skill).clamp(0.,.42)
    believe=((power-.16)*12.).sigmoid()*((confidence-.31)*8.).sigmoid()
    if style=="Free":limit=g*0.
    else:limit=g*(1.-believe)*.095*lam
    if style=="Discount":limit=limit*1.62
    if style=="Hard":limit=limit*2.7
    if style=="TravelOnly":limit=.225*g*(1.-believe)
    return feat,frame,periodic,aperture,adv,limit


def fit(fields,h,r,y,style):
    feat,frame,*_=parts(fields,h,r,style)
    target=y.double()/h[0][:,:1]
    unit=(rms(frame[:,0])*.43+.86).clamp(.5,4.)
    gram=P.upper(P.gram(frame/unit[:,None],target/unit))
    return feat,gram


def decide(fields,h,r,bank,style):
    feat,frame,periodic,ap,adv,limit=parts(fields,h,r,style)
    H,w,d,s=P.evidence(feat,bank,"Model",128,.58)
    reg=.013*(1.+3.*s+.014*d.clamp_max(24.))
    u,tab=P.solve(H,w,reg,10,13,.012)
    act=P.mix(frame,u)
    # A directional scan with a source-wise movement charge.
    if style=="Robust":limit=limit*1.22
    if style=="LongRange":limit=limit*.5
    if style=="Proposal":limit=0.*limit
    if style in ("Robust","Discount","Hard","TravelOnly","LongRange"):
        act=shrink(H,w,reg,u,act,limit)
    return ((1.-ap)*act+ap*periodic)*h[0][:,:1],tab


def shrink(H,w,reg,u,act,limit):
    gram=P.expand(H,u.size(1)+1)
    s=gram[:,:,:-1,-1]
    v=gram[:,:,:-1,:-1]
    a=u[:,None,:]
    c2=(((v@a[...,None])[...,0])*a).sum(2).clamp_min(0.)
    inner=(s*a).sum(2)
    lower=torch.zeros_like(limit)
    upper=torch.ones_like(limit)
    eps=limit/(1.-limit)
    charge=(w*c2.sqrt()).sum(1,keepdim=True)*eps
    for _ in range(10):
        mid=.5*(lower+upper)
        num=mid*c2+inner
        norm=(mid*(num+inner)+gram[:,:,-1,-1]).clamp_min(0.)
        slope=((w*num)*(norm+.012**2).rsqrt()).sum(1,keepdim=True)
        far=slope+charge+mid*reg*u.square().sum(1,keepdim=True)>0.
        lower=torch.where(far,lower,mid)
        upper=torch.where(far,mid,upper)
    return act*lower


def run(fields,h,r,bank,style):
    def one(j):
        a=slice(j,j+256)
        return decide(subset(fields,a),subset(h,a),r[a],bank,style)
    return joined(one(j)for j in range(0,len(r),256))
