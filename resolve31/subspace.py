"""Test whether two independent continuations *point* in the same direction.

The comparison uses directions in an orthonormal output basis. It does
not observe a single central cell. Competing predictions induced by
different dynamics are projected on the common and transverse subspaces.
The component orthogonal to agreement needs positive support in the
conditional source risk to enter the forecast. The confidence values
are observable diagnostics. They are not calibrated probabilities.
"""
import torch
from . import coupling
from escape30.laws import rms,cosine,bound

EXPERIMENTS=("Compass","Open","Join","Pace","Widen","Lateral","Always",
             "Loose","Thick","Base","Shrink","Robust","Shared","Along",
             "Plain","Focus","Axial","Shorter","Straight","Orient","Cautious","Witness","Reach","Gate","Limit","Apex","Narrow","Waves",
             "Act","Slow","Twin","FlowGate","SourceGate","OpenGate","Fluid","Soft","Least",
             "Confirm","Weigh","Share","Product","Scale","Signal","Basis","Multiple",
             "Both","Quiet","Rank","Reject","Reduced","Align","WideRange","NoProof",
             "Exact","Coarse","NetOnly","Unstable","PathOnly","NoMotion")


def resolve(t,net,edge,lin,rate,flag,flow,style):
    vals,diag,state,profile,mech,clock=coupling.split(t)
    prior=mech.square()
    # Attenuate the direction inferred from only one of the two
    # history representations if they disagree. Two measured flanks
    # can strongly constrain one orientation but not the other.
    change=bound(vals[:,32:48]/rate,rate.new_tensor(4.))
    paired=bound(vals[:,16:32]/rate,rate.new_tensor(4.))
    branch=bound(vals[:,48:64]/rate,rate.new_tensor(4.))
    agree=cosine(change,paired)
    agree2=cosine(edge,lin)
    key=flag[:,4:5]
    strength=flag[:,5:6]
    signal=flag[:,9:10]
    peak=flag[:,:4].mean(1,keepdim=True)
    sig=torch.sigmoid
    # Credibility of a transported scalar depends jointly on
    # directed agreement and supporting measurements on the flanks.
    a=sig(17.*(strength-.63))
    b=sig(13.*(key-.22))
    c=sig((signal-35.)*.105)
    r=sig(8.*(peak+.02))
    k=(.41*a+.39*b+.20*r)*(.43+.57*c)
    if style=="Loose":k=k.sqrt()
    if style in ("Thick","Cautious"):k=k.square()
    if style=="Open":k=1.+0.*k
    if style=="Straight":k=c
    # Empirical rotational alignment. No spatial phase estimate
    # is reused as a label or a pseudo-measurement at the target.
    w=.31*(agree2*.5+.5)
    route=lin+w*(edge-lin)
    if style=="Lateral":route=lin
    if style=="Join":route=.5*(edge+lin)
    if style=="Plain":route=edge
    if style=="Always":route=branch
    if style=="Orient":route=paired
    if style=="Pace":route=change
    smooth=.5*(1.+agree)
    cue=(.55+.45*smooth)*branch
    turn=route/rms(route)
    projection=(net*turn).mean(1,keepdim=True)*turn
    valid=cosine(net,route)
    trust=sig(4.*(valid-.04))
    # A nonstationary history that cannot be continued by a wave or
    # an instantaneous balance is where a motion prior is most useful.
    # Apply the same rule to all rows, with no target grouping.
    extent=profile[:,12:13]/.56
    slow=sig((-2.25-extent)*3.)
    fade=sig((extent+2.38)*3.8)*sig((-extent-.27)*6.)
    if style=="Widen":fade=(1.-slow)*flow
    if style=="Shorter":fade=fade*.5
    gate=(1.-fade)+fade*(.12+.60*k+.28*trust)
    if style=="Shared":gate=(1.-fade)+fade*(.03+.97*k*trust)
    if style=="Cautious":gate=gate.square()
    if style=="Open":gate=gate*0.+1.
    if style=="Along":net=net+fade*(projection-net)
    net=gate*net
    path=(.13+1.52*k)*route
    if style=="Robust":path=k*route
    if style=="Axial":cue=projection
    # Profile, increment and clock posterior. Preserve the original
    # source metric for trends nearly stationary over the history.
    metric=torch.cat([.72*key,.62*strength,.53*c,.84*peak,.47*agree,
                      .34*agree2,.58*valid,.85*k,.64*trust,.84*gate,
                      .56*diag[:,1:3],.48*diag[:,4:5],.32*state,
                      .16*profile,.91*mech,.37*clock],1)
    if style=="Base":metric=metric*0.
    if style=="Focus":metric=metric*1.65
    if style=="Shrink":metric=metric*.47
    if style in EXPERIMENTS[21:]:
        # Prefer cross-validated flow when a measured perturbation
        # crosses the guard ring coherently. Also attenuate the
        # learned forecast if the cross-plane motion is unresolved.
        gap=sig(12.*(key-.195))*sig(8.*(strength-.5))
        link=sig(15.*(strength-.594))
        steady=sig(8.*(peak+.04))
        check=(.16+.84*c)*(.21*steady+.47*link+.32*gap)
        strength0=(.075+.925*check)
        h=sig(4.*(extent+2.53))*sig(6.*(-extent-.18))
        if style in ("Limit","SourceGate"):h=sig(5.*(extent+2.53))*sig(8.*(-extent-.21))
        if style=="FlowGate":h=flow
        if style=="Narrow":h=sig(5.*(extent+2.3))*sig(7.*(-extent-.36))
        if style=="Least":h=(1.-slow)*sig(8.*(-extent-.19))
        amplitude=(strength0*(.48+.52*trust)).pow(1.75)
        if style=="Soft":amplitude=strength0
        if style=="Apex":amplitude=amplitude.square()
        if style=="OpenGate":amplitude=1.+0.*amplitude
        if style=="Twin":amplitude=amplitude*.5+.5*trust
        if style=="SourceGate":amplitude=amplitude+.73*prior[:,:2].sum(1,keepdim=True)*(1.-amplitude)
        target=(1.-h)+h*amplitude
        net=net*target/gate
        gate=target
        if style=="Fluid":cue=change
        if style=="Waves":cue=lin
        if style=="Act":cue=paired
        if style=="Slow":route=lin
        if style=="Reach":route=.5*(edge+lin)
        path=(.2+1.30*check)*route
        if style=="Gate":path=route*check*1.15
        if style=="Limit":path=route*(sig(14.*(strength-.56))*(.12+.88*c))
        cue=cue*target
        metric=torch.cat((metric*.52,.75*check,.82*h,.67*gate),1)
        if style in EXPERIMENTS[37:]:
            # Smoothly contract in proportion to the plausibility of a
            # latent cross-flow. Law ordering is fixed in sources.py.
            # The initial two wave laws and the slow Stokes limit have
            # very different time scales from the broad thermal catalog.
            familiarity=prior[:,:2].sum(1,keepdim=True)
            inertia=prior[:,8:9]+prior[:,9:10]
            thermal=prior[:,2:3]+prior[:,-2:].sum(1,keepdim=True)
            relax=sig(6.*(extent+2.4))*sig(-6.*(extent+.26))
            shift=(1.-familiarity)*(1.-inertia)*relax
            shift=shift.clamp(0.,1.)
            if style=="Scale":shift=relax
            if style=="Product":shift=thermal*relax
            if style=="Quiet":shift=shift.sqrt()
            if style=="NoProof":shift=0.*shift
            if style=="WideRange":shift=1.-familiarity
            if style=="Weigh":shift=(.45+.55*thermal)*shift
            if style=="Share":amplitude=trust*strength0
            if style=="Reject":amplitude=(.1+.9*check).square()
            if style=="Reduced":amplitude=amplitude.square()
            if style=="Align":amplitude=trust
            if style=="Unstable":amplitude=0.*amplitude
            if style=="PathOnly":amplitude=1.+0.*amplitude
            if style=="Rank":amplitude=amplitude+.13
            h=(1.-shift)+shift*amplitude
            net=net*h/gate
            gate=h
            # Transfer uncertainty to the corresponding response space.
            # A low-rank agreement between the two predictions is cast
            # as a separate action from the unrestricted field.
            route=.5*(edge+lin)
            path=(.26+check)*route
            cue=branch*gate
            if style=="Multiple":cue=projection
            if style=="Basis":cue=cue+.4*(paired-change)
            if style=="Both":cue=change*h
            if style=="Signal":path=(.26+check)*lin
            if style=="Coarse":cue=projection*gate
            if style=="Exact":cue=0.*cue
            if style=="NetOnly":cue=0.*cue;path=0.*path
            if style=="NoMotion":metric=metric*0.
            metric=metric*(1.-.77*familiarity)
    return net,path,cue,gate,metric*(1.-.88*slow)
