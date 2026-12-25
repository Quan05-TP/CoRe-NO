"""Action-space transfer with an explicit out-of-subspace alternative.

A candidate is a rule to continue the observed field. Its values can
be different on each member of a neighborhood. A fixed prediction
basis would collapse this method to a local regression on the field.
A fixed ordered list of physical *rules* is sufficient here.
"""
import torch
from . import potential as P,conditional as F
from escape30.laws import rms,cosine,bound
from inverse29.stage import subset,joined

SIZE=10
TOP=128
MODE="Adaptive"
cat=F.cat


def derive(fields,parts,style):
    base=style if style not in ("Adaptive","Single","Extra")else "Model"
    g,per,cycle,shot,rev,flat,sp,col,rig,sc,local,bridge,lock,flag,signal,at,carrier=parts
    metric,raw,refs,opts=F.describe(fields,parts[:-1],base)
    periodic,net,ridge,wave,edge,lin,heat,profile,rough,incident,avg=opts.unbind(1)
    aperture,flow,pulse,off=refs.split(1,1)
    rate=g[:,:1]
    slope=g[:,2:3]
    grad=g[:,3:4]
    hot=g[:,10:11]
    x=carrier[:,16:21]
    guide=bound(carrier[:,:16]/rate,g.new_tensor(4.))
    fit,omega,res,peak,score=x.split(1,1)
    sig=torch.sigmoid
    guided=sig(17.*(fit-.67))*sig(8.*(.48-res))
    if style in ("OnlyNet","NoPhase","NoCarrier"):
        guide=guide*0.
        guided=guided*0.
        x=x*0.
    # A stratified plane can strongly identify vertical changes while
    # leaving the phase of a lateral mode ambiguous. Supply directional
    # deviations of the forecast as separate actions.
    grid=net.view(-1,4,4)
    level=grid.mean((1,2),keepdim=True)
    cross=(grid-grid.mean(1,keepdim=True)).flatten(1)
    depth=(grid.mean(1,keepdim=True)-level).expand_as(grid).flatten(1)
    high=wave-wave.mean(-1,keepdim=True)
    if style=="NoBands":cross=depth=high=0.*cross
    # Allow a slow unknown circulation to share the neural predictor
    # without committing it to a direction if the more direct model
    # cannot reproduce the evidence seen on an exterior flank.
    prior=(.45*sig(14.*(flag[:,5:6]-.42))+.12)*(1.-off*.78)
    local=.5*(edge+lin)
    long=.5*(heat+profile)
    if style=="NoLink":prior=0.*prior
    if style=="Wide":prior=prior*0.+1.
    if style=="NoFlow":prior=prior*0.
    memo=avg if style!="LinearAtlas" else ridge
    angular=guided*guide
    current=prior*flow*local
    distant=prior*flow*long
    supplementary=carrier[:,21:]
    if supplementary.size(1)>0:
        from . import coupling
        scale={"Faint":.43,"Strong":1.75,"Deep":2.6}.get(style,1.)
        hypothesis,distinction=coupling.geometry(supplementary,net,rate,style,scale)
        if style not in ("Adaptive","Uncoupled"):
            metric=cat(metric,distinction)
            if style not in ("SameActions","NoFlow","NoHeat","NoLink"):
                distant=hypothesis
            if style in ("Separated","RayPath","Bayes"):
                current=flow*lin
            if style=="RayPath":
                current=flag[:,5:6].clamp(0.,1.)*lin
            if style=="Bayes":memo=ridge
        from . import subspace
        if style in subspace.EXPERIMENTS or style in ("Multi","Light","Crossing","Variable","Continuity","Finite","Chance","Clip","Median","ClockGate","Case","LimitRate","Fold"):
            metric=metric[:,:-distinction.size(1)]
            variant={"Multi":"Quiet","Light":"Confirm","Crossing":"Reach","Variable":"Quiet",
                     "Continuity":"Basis","Finite":"Quiet","Chance":"Reduced","Clip":"Share",
                     "Median":"Quiet","ClockGate":"Quiet","Case":"Quiet","LimitRate":"Quiet","Fold":"Quiet"}
            net,current,distant,gate,ident=subspace.resolve(
                   supplementary,net,edge,lin,rate,flag,flow,variant.get(style,style))
            if style in variant:
                d=(g[:,2:3].clamp_min(1.e-7)).log()
                tau={"Variable":-2.65,"Finite":-1.94,"LimitRate":-3.65}.get(style,-2.2)
                beta=sig(6.*(d-tau))
                if style=="Fold":beta=beta.square()
                if style=="ClockGate":beta=beta*sig(5.*(-d-.32))
                if style=="Case":beta=beta*(1.-.89*coupling.split(supplementary)[4][:,:2].square().sum(1,keepdim=True))
                if style=="Median":beta=sig(6.*(d+2.1))*sig(6.*(-d-.35))
                current=beta*current+(1.-beta)*(prior*flow*local)
                distant=beta*distant+(1.-beta)*(prior*flow*long)
                ident=beta*ident
                net=net+(1.-beta)*(opts[:,1]-net)
                gate=(1.-beta)+beta*gate
            metric=cat(metric,ident)
            memo=memo*gate
            cross=cross*gate
            depth=depth*gate
    frame=torch.stack([net,memo,pulse*wave,pulse*incident,current,
             distant,angular,cross,depth,pulse*high],1)
    if style=="Single":
        frame=frame.clone()
        frame[:,1:]=0.
    if style=="OldFrame":frame=raw
    phase=cat(.95*x[:,:1],.47*x[:,1:2],.67*x[:,2:3].asinh(),
              .33*x[:,4:5].div(24.).asinh(),.48*guided)
    signal=cat(.54*cosine(guide,net)*guided,.42*cosine(wave,guide)*guided,
               .42*(rms(angular)*2.).asinh(),.57*aperture)
    if style=="NoConsensus":signal=signal*0.
    if style=="NoDynamics":phase=phase*0.
    if style=="ProfileMetric":
        metric=metric[:,:12]
        phase=phase*0.
        signal=signal*0.
    oscillation=rms(cross)/rms(net)
    size=rms(depth)/rms(net)
    extra=cat(oscillation,size)*.54
    if style=="NoConsensus":extra=extra*0.
    if style=="NoAngle":signal=signal*0.
    feat=cat(metric,phase,signal,extra).clamp(-8.,8.)
    return feat,frame,periodic,aperture,opts


def fit(fields,parts,y,style):
    feat,frame,periodic,aperture,opts=derive(fields,parts,style)
    target=y.double()/parts[0][:,:1]
    unit=(rms(frame[:,0])*.43+.86).clamp(.5,4.)
    if style=="PlainUnits":unit=unit*0.+1.
    gram=P.upper(P.gram(frame/unit[:,None],target/unit))
    if style=="Global":
        # This ablation uses a fixed source set. The fixed sample is
        # chosen from a private permutation, without target comparisons.
        order=torch.randperm(len(y),generator=torch.Generator().manual_seed(31716))
        gram=gram[order[:TOP].to(gram.device)]
        feat=feat[:TOP]*0.
    return feat,gram


def decide(fields,parts,lib,style=MODE,witness=False,n=TOP,temp=.58,lamb=.013,steps=13,smooth=.012):
    feat,frame,periodic,aperture,opts=derive(fields,parts,style)
    _,net,ridge,wave,edge,lin,heat,profile,rough,incident,avg=opts.unbind(1)
    if style=="Global":feat=feat*0.
    H,w,dist,conc,ix=P.evidence(feat,lib,style,n,temp,indices=True)
    if style=="WeakAnchor":lamb*=.16
    if style=="HeavyAnchor":lamb*=5.
    if style=="Square":lamb*=.5
    reg=lamb*(1.+3.*conc+.014*dist.clamp_max(24.))
    u,table=P.solve(H,w,reg,frame.size(1),steps,smooth,style=="Square")
    z=P.mix(frame,u)
    y=z+aperture*(periodic-z)
    # Pure controls are reported before and after source adjustment.
    if style=="Atlas":y=ridge
    if style=="Kernel":y=avg
    if style=="Ray":y=wave
    if style=="Direct":y=.5*(ridge+net)
    if style=="Carrier":y=parts[-1][:,:16]/parts[0][:,:1]
    if style=="Blend":
        pulse=((parts[0][:,2:3]-.33)*12.).sigmoid()*((.68-parts[0][:,3:4])*9.).sigmoid()
        y=(1.-pulse)*net+pulse*(.5*wave+.5*net)
    if style=="Period":y=periodic
    if style=="CapOnly":y=heat
    if style=="Boundary":y=lin
    if style=="Certified":
        y=torch.where((table[:,2:3]>.13)|(aperture>.95),y,torch.zeros_like(y))
    rate=parts[0][:,:1]
    # Columns 64..71 are distance, effective inverse sample size,
    # slope penalty, improvement, movement charge, tolerance, win
    # frequency on the local source law, and optimization gap bound.
    diag=cat(dist,conc,reg,table[:,:4],table[:,6:7])
    group=torch.stack([u[:,[0,7,8]].abs().sum(1),u[:,[2,3,6,9]].abs().sum(1),
                       u[:,[4,5]].abs().sum(1),u[:,1].abs()],1)+1.e-12
    mass=group/group.sum(1,keepdim=True)
    out=y*rate,z*rate,periodic*rate,ridge*rate,diag,mass
    if witness:return out+(ix.to(torch.int32),w,cat(frame,periodic[:,None]),cat(u,aperture,table))
    return out


def run(fields,parts,lib,style=MODE,witness=False,batch=384,**opts):
    def apply(j):
        a=slice(j,j+batch)
        return decide(subset(fields,a),subset(parts,a),lib,style,witness,**opts)
    return joined(apply(j) for j in range(0,len(parts[0]),batch))
