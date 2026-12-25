"""Learn which mechanisms can be continued into the unseen interior.

Candidate columns span time-aligned waves, circulation, local transport,
a numerical-source inverse and a neural forecast. Learn combinations
in the source action space, rather than copying a source field value or
assuming corresponding orthogonalized directions across different systems.
"""
import torch
from . import potential as Q,directions as D
from escape30.laws import cosine,bound,rms


def cat(*parts):
    return torch.cat(parts,1)


def describe(fields,parts,style="Model"):
    g,per,cycle,shot,rev,flat,sp,col,rig,sc,local,bridge,lock,flag,signal,at=parts
    network,particles,views,q=fields
    rate,level,t,lag,coh,peak,recent,noise,across,spatial,hot,grad,agree,hor,dis=g.split(1,1)
    restrict=lambda z,maxr:bound(z.double()/rate,g.new_tensor(maxr))
    net=restrict(network,4.)
    first,second,diag=at[:,:16],at[:,16:32],at[:,32:]
    edge=restrict(local,2.6)
    heat=restrict(col,3.)
    profile=restrict(sc[:,3:19],3.)
    lin=restrict(bridge,2.6)
    ridge=restrict(first,5.)
    avg=restrict(second,5.)
    incident=restrict(shot,7.)
    rough=restrict(sp[:,6:22],7.)
    wave=restrict(sp[:,38:54],12.)
    periodic=restrict(per[:,:16],12.)
    power=cycle[:,:1]
    difference=power-cycle[:,1:2]
    odds=cycle[:,8:9]-torch.maximum(sp[:,1:2]/.53,sp[:,4:5]/.32)
    sig=torch.sigmoid
    # A single, explicitly known-generator positive control. Other
    # proposals use only exterior-dependent source results.
    aperture=sig((power-3.)*1.8)*sig(difference*2.8)*sig((odds-20.)/4.5)
    pulse=sig((t-.33)*12.)*sig((lag.new_tensor(.68)-lag)*9.)
    flow=sig((.21-t)*14.)*sig((lag-.5)*11.)
    off=sig((hot-1.58)*7.)*sig((.31-spatial)*17.)*flow
    if style=="NoAperture":aperture=aperture*0.
    if style=="Reverse":
        incident=restrict(rev,7.)
        rough=restrict(sp[:,22:38],7.)
        wave=restrict(sp[:,54:70],12.)
    if style=="NoRefine":wave=rough
    if style=="NoPhase":incident=rough=wave=wave*0.
    if style=="NoFlow":heat=profile=lin=edge=lin*0.
    if style=="NoEdge":lin=edge=lin*0.
    if style=="NoHeat":heat=profile=heat*0.
    if style=="NoAtlas":ridge=avg=ridge*0.
    if style=="NoNet":net=net*0.
    if style=="OnlyNet":
        ridge=avg=incident=rough=wave=lin=edge=heat=profile=heat*0.
        aperture=aperture*0.
    if style=="StaticEvidence":pulse=flow=off=0.*pulse+.5
    # Meter the strength of unavailable actions without a hard class.
    # Two independent spatial frequency contrasts share the gain of
    # their parent hypothesis prior to the correction.
    wave0=pulse*wave
    heat0=flow*heat
    slow=flow*lin
    center=net.mean(1,keepdim=True).expand_as(net)
    wavesmall=wave0-wave0.mean(1,keepdim=True)
    if style=="NoBands":center=wavesmall=center*0.
    frame=torch.stack([net,ridge,wave0,pulse*incident,slow,flow*edge,heat0,
                       flow*profile,center,wavesmall],1)
    if style=="Single":
        frame=frame.clone()
        frame[:,1:]=0.
    if style=="AtlasMean":frame[:,1]=avg
    if style=="Rough":frame[:,2]=pulse*rough
    if style=="Extra":
        op,mask=D.orthogonal()
        lower=D.bandwise(net,op.to(net),mask.to(net))[:,1]
        frame=cat(frame,torch.stack([lower,pulse*rough,avg],1))
    # Fixed metric in the observable history and competing responses.
    # The same metric is used for every system.
    device=(.83*t.clamp_min(.0001).log()).clamp(-6.,1.1)
    body=cat(device,lag*1.15,coh*1.1,spatial*.87,hot*.54,recent*.6,
             dis*.62,noise*.54,hor*.45,grad*.28,agree*.37,peak*.45)
    phase=cat(1.8*sp[:,[0,3]],(sp[:,1:2]/16.).asinh()*.64,
              (sp[:,4:5]/12.).asinh()*.72,sp[:,70:71]*.36,sp[:,73:74]*.68,
              (sp[:,71:72]/38.).asinh()*.44)
    fluid=cat(sc[:,:1]*.65,(sc[:,1:2]/22.).asinh()*.41,(signal/38.).asinh()*.64,
              flag[:,4:6]*.52,flag[:,:4].mean(1,keepdim=True)*.85)
    if style in ("NoPhase","OnlyNet"):phase=phase*0.
    if style in ("NoFlow","OnlyNet"):fluid=fluid*0.
    context=cat(body,phase,fluid,off)
    dispersion=lambda v:rms(((v.double()-v.double().mean(1,keepdim=True))/rate[:,None]).flatten(1))
    width=cat(dispersion(particles),dispersion(views))
    if style=="NoNet":width=width*0.
    levels=cat(rms(net),rms(wave0),rms(ridge),rms(slow),rms(heat0),width)
    levels=(2.7*levels).asinh()*net.new_tensor([.9,.56,.49,.27,.29,.58,.62])[None]
    directions=cat(cosine(net,wave)*pulse,cosine(net,ridge),cosine(wave,ridge)*pulse,
            cosine(net,edge)*flow,cosine(net,lin)*flow,cosine(net,heat)*flow,
            cosine(heat,profile)*flow,cosine(edge,lin)*flow)*.52
    radial=cat(rms(net-center)/rms(net),rms(wavesmall)/rms(wave0)*pulse)*.53
    agreement=cat(levels,directions,radial)
    other=cat(diag[:,:2]*.72,diag[:,3:4].asinh()*.42,diag[:,5:6]*.56)
    if style in ("NoAtlas","OnlyNet"):other=other*0.
    if style=="NoDynamics":context=context*0.
    if style=="NoConsensus":agreement=agreement*0.
    if style=="NoMotionMetric":other=other*0.
    metric=cat(context,agreement,other).clamp(-9.,9.)
    refs=cat(aperture,flow,pulse,off)
    alternatives=torch.stack((periodic,net,ridge,wave,edge,lin,heat,profile,rough,incident,avg),1)
    return metric,frame,refs,alternatives


def fit(fields,parts,y,style):
    feat,frame,refs,alternatives=describe(fields,parts,style)
    target=y.double()/parts[0][:,:1]
    # A change of the unit multiplies ALL terms in a source loss by
    # the same scalar. Every unit in the denominator is exterior-only.
    adjustment=(rms(frame[:,0])*.43+.86).clamp(.5,4.)
    if style=="PlainUnits":adjustment=adjustment*0.+1.
    G=Q.gram(frame/adjustment[:,None],target/adjustment)
    return feat,Q.upper(G)


def resolve(fields,parts,lib,style="Model",witness=False,n=96,temp=.62,lamb=.016,steps=12,smooth=.012):
    feat,frame,refs,alternatives=describe(fields,parts,style)
    aperture,flow,pulse,off=refs.split(1,1)
    periodic,net,ridge,wave,edge,lin,heat,profile,rough,incident,avg=alternatives.unbind(1)
    flat,wt,dist,conc=Q.evidence(feat,lib,style,n,temp)
    if style=="WeakAnchor":lamb*=.16
    if style=="HeavyAnchor":lamb*=5.
    reg=lamb*(1.+3.*conc+.014*dist.clamp_max(24.))
    if style=="Square":reg=reg*.5
    u,table=Q.solve(flat,wt,reg,frame.size(1),steps,smooth,style=="Square")
    decision=Q.mix(frame,u)
    # Conditioning on the known-generator control is a distinct,
    # auditable step. It does not claim a general recovery guarantee.
    y=decision+aperture*(periodic-decision)
    if style=="Atlas":y=ridge
    if style=="Kernel":y=avg
    if style=="Neural":y=net
    if style=="Ray":y=wave
    if style=="Direct":y=.5*(ridge+net)
    if style=="Blend":y=(1.-pulse)*net+pulse*(.5*wave+.5*net)
    if style=="CapOnly":y=heat
    if style=="Boundary":y=lin
    rate=parts[0][:,:1]
    diag=cat(dist,conc,reg,table[:,:4],table[:,6:7])
    group=torch.stack([u[:,[0,8]].abs().sum(1),u[:,[2,3,9]].abs().sum(1),u[:,[4,5,6,7]].abs().sum(1),u[:,1].abs()],1)+1.e-12
    mass=group/group.sum(1,keepdim=True)
    out=y*rate,net*rate,decision*rate,ridge*rate,diag,mass
    if witness:
        # Save all source Gram factors (upper triangle), weights, query
        # actions, solution and inputs for independent CPU verification.
        return out+(flat,wt,cat(frame,periodic[:,None]),cat(u,aperture,table))
    return out
