"""Observable components of a conditional state ensemble.

All calls use only measured exterior quantities. The bank fixes a
discrete topology, allows a different continuous dilation per fit, and
mixes two propagation orders. A second moment is formed in the 15
dimensional target contrast space. Blocked residuals inform the prior
weight of the state estimate relative to the spatial estimate.
"""
import torch
from . import reconcile98 as rec,transfer104 as local
from .design80 import rms,ctr
from .bridge89 import blend

CANDIDATES=("State","Packet","Prior","Condition","Reverse","Earlier","Hard","Past",
          "Mean","Cut","PacketChoice","Single","Twin","First","Middle",
          "Last","Outside","HardPacket","HardEarlier","FlatPacket")
MATCH=("Observable","NoState","NoInitial","NoCondition","Reverse","NoScale",
       "Grid","NoMotion","NoTransfer","NoComponent","Raw","Blocked","FixedHistory",
       "PacketChoice","Equal","Earlier","MeanOnly","GridMean","Evidence","Coherent",
       "RawLocal","SingleWinner","Average","FirstOrder","NoJoint","NoSpatial","Static")
INFO=("fit","held","current","clock_mass","amplitude","update","conditional",
      "noise","gain","cost","lag","mode","anchor","order","spread","posterior",
      "trust","recover","uncertainty","timing","law","single","confidence",
      "active","surprise","a","b","damping","support","energy","period","gate",
      "dimension","var","ambiguity","signal","displacement","identified","outside",
      "held_gate","contrast_risk","mass")


def conditional(z,v,L,unit,g):
    ans,mix,stats=rec.profiler(z,v,unit)
    fit,held,pkt,peak,amp,bound=(v[...,j]for j in (3,4,8,14,10,20))
    cost=(.23*(fit+.000005).log()+.26*(held+.0004).log()+.51*(pkt+.00004).log()
             -.12*peak.log()+.50*(amp-1.75).clamp(0.,4.))
    prob=(-6.*cost).softmax(-1)
    pick=cost.argmin(-1)
    length=L.gather(1,pick)
    mean=ans[:,:,0]
    weight=mix[:,:,rec.ROLES.index("Stable"if g==14 else "Coherent")]
    # With a narrow extrapolation gap, a model with a poor fit at the
    # correct time can be worse than spatial continuation. The same
    # safeguards apply in every branch of the controlled comparison.
    wfar=rec.curve(stats[...,1]/.65)*rec.curve((stats[...,4]-1.65).clamp_min(0.)/.47)
    wnear=rec.curve(stats[...,1]/.42)*rec.curve(stats[...,6]/.50)
    w=weight*(wfar if g==14 else .8+.2*wnear)
    # Exterior evidence and contrast-specific disagreement are distinct.
    # Bound the leverage of any single mode before fitting a covariance.
    A=ctr(z[...,0,:]-mean[:,:,None,:])/unit[...,None,None]
    gram=A.transpose(-1,-2)@(A*prob[...,None])
    trace=gram.diagonal(dim1=-2,dim2=-1).sum(-1)
    err=stats[...,6]
    dispersion=((err.clamp_max(2.)*.28)**2+.015)
    tau2=.36 if g==14 else .16
    I=torch.eye(16,dtype=torch.double,device=z.device)
    M=I+(gram+dispersion[...,None,None]*I)/tau2
    shape=torch.linalg.cholesky_ex(M)
    assert not shape.info.any()
    R=tau2/(tau2+dispersion)
    proj=torch.cholesky_inverse(shape.L)
    dim=proj.diagonal(dim1=-2,dim2=-1).sum(-1)-R
    risk=trace/16.+err.clamp_max(1.e6).square()
    def get(k):return ans[:,:,rec.ROLES.index(k)]
    def select(k):return rec.top(z[:,:,:,k],pick)
    # A pair of passive paths does not use the current innovation in
    # the final state. The cost of inferring the clock is held constant.
    choices=[mean,get("NoState"),get("Initial"),get("Innovation"),get("Reversed"),
             get("Past"),select(0),select(1),z[...,0,:].mean(2),
             rec.top(z[:,:,:,0],held.argmin(-1)),rec.top(z[:,:,:,0],pkt.argmin(-1)),
             get("First"),get("Second"),get("First144"),get("Match"),get("First176"),
             get("OffGrid"),select(6),select(2),
             z[...,6,:].mean(2)]
    values=torch.stack(choices,2)
    assert len(CANDIDATES)==values.size(2)
    return dict(values=values,summary=stats,w=w,weight=weight,project=proj,dim=dim,
                risk=risk,variance=trace/16.,period=length,peak=peak,aux=ans,mix=mix)


def component(a,base,k=0,op=True):
    y=a["values"][:,:,k]
    u=y-base
    if op:u=(a["project"]@u[...,None])[...,0]
    return ctr(base+a["w"][...,None]*u)


def spatial(x,g,linear,raw,ds,historic,nonpar,kn,chart):
    space,q=local.spatial(x,g,linear,raw,ds,historic,nonpar,kn,chart)
    # Use the corner-transfer head under strong stable historical
    # prediction, retaining the spatial kernel under high smoothness.
    risk=ds[...,4]
    trust=ds[...,2]
    easy=((.18-risk)/.14).clamp(0.,1.)*((q[...,12]-.972)/.024).clamp(0.,1.)
    vulnerable=((risk-.77)/.13).clamp(0.,1.)
    update=1.-(1.-easy)*(1.-vulnerable)*(1.-(1.-trust)**2)
    if g==4:
        update=1.-(1.-update)*(1.-((risk-.33)/.21).clamp(0.,1.))
    strength=update*(.4+.6*(1.-trust)) if g==4 else update
    strength=torch.maximum(strength,easy)
    # Continue with the shared extrapolator when exterior directions
    # lack support. No unrelated packet or time enters this path.
    combined=blend(raw[:,:,0],space[:,:,0],strength)
    passive=blend(raw[:,:,1],space[:,:,1],strength)
    spatial_only=blend(raw[:,:,6],space[:,:,3],strength)
    return ctr(combined),ctr(passive),ctr(spatial_only),space,q


def answer(cache,field,unit,g):
    basic,passive,only,space,q=field
    free=cache["free"]
    frozen=cache["frozen"]
    fixed=cache["base"]
    call=lambda k:component(free,basic,k)
    answer=call(0)
    z=free["values"][:,:,0]
    w=free["w"]
    axis=free["summary"]
    stored=component(fixed,basic)
    frozen0=component(frozen,basic)
    scalar=component(free,basic,op=False)
    # Two already registered fixed-grid readers serve as alternatives.
    stable=blend(basic,z,free["weight"])
    other=blend(basic,fixed["values"][:,:,0],fixed["weight"])
    first=blend(basic,z,free["mix"][:,:,0])
    alternate=blend(basic,z,free["mix"][:,:,11])
    high=component(free,space[:,:,0])
    nojoint=component(free,space[:,:,7])
    stats=torch.stack((answer,call(1),call(3),call(2),call(4),frozen0,
                 stored,component(free,passive,1),basic,scalar,z,call(9),
                 component(free,only),call(10),call(8),call(5),stable,other,
                 first,alternate,high,call(6),.5*(stored+answer),call(11),
                 nojoint,component(free,0.*basic),passive),2)
    delta=rms(answer-basic)/unit
    target=rms(z)/unit
    meaningful=free["dim"]*w
    # These are fitted diagnostics, not calibrated frequentist bounds.
    features=torch.stack((free["period"],w,free["dim"],free["variance"],free["risk"],
        target,delta,meaningful,rms(z-basic)/unit,free["weight"],rms(answer)/unit,q[...,0]),-1)
    output=torch.cat((axis,features),-1)
    assert stats.shape[2]==len(MATCH) and output.shape[-1]==len(INFO)
    assert stats.isfinite().all() and output.isfinite().all()
    return ctr(stats),output
