"""Transfer a direction only at scales supported by the exterior.

The same law is applied in every physical setting. The source posterior
uses just one row of measured history. Each diagnostic is invariant to
adding a constant and to multiplying the measurements by a positive
constant, apart from floors for vanishing signal and roundoff.
"""
import torch
from . import coupling
from escape30.laws import rms,cosine,bound


def identify(t,net,edge,lin,rate,flag,style):
    vals,diag,state,profile,mech,clock=coupling.split(t)
    paired=bound(vals[:,16:32]/rate,rate.new_tensor(4.))
    change=bound(vals[:,32:48]/rate,rate.new_tensor(4.))
    branch=bound(vals[:,48:64]/rate,rate.new_tensor(4.))
    if style=="NoAtlas":
        paired=change=branch=0.*branch
        mech=mech*0.
        clock=clock*0.
        state=state*0.
        diag=diag*0.
    if style=="NoLink":
        flag=flag*0.
    sig=torch.sigmoid
    # Held-out flank responses. Each of the four held-out scores is
    # computed with its own measurements excluded from the fit.
    key=flag[:,4:5]
    strength=flag[:,5:6]
    c=sig((flag[:,9:10]-35.)*.105)
    peak=flag[:,:4].mean(1,keepdim=True)
    a=sig(17.*(strength-.63))
    b=sig(13.*(key-.22))
    k=(.41*a+.39*b+.20*sig(8.*(peak+.02)))*(.43+.57*c)
    gap=sig(12.*(key-.195))*sig(8.*(strength-.5))
    check=(.16+.84*c)*(.21*sig(8.*(peak+.04))+.47*sig(15.*(strength-.594))+.32*gap)
    agree=cosine(change,paired)
    agree2=cosine(edge,lin)
    route=lin+.31*(agree2*.5+.5)*(edge-lin)
    valid=cosine(net,route)
    trust=sig(4.*(valid-.04))
    if style=="NoConsensus":
        trust=trust*0.+.5
        agree=agree2=valid=valid*0.
    # Columns 0,1 in both memories are the two in-source wave
    # generators. Columns 8,9 cover Stokes and slow 2D flow.
    prior=mech.square()
    familiarity=prior[:,:2].sum(1,keepdim=True)
    inertia=prior[:,8:9]+prior[:,9:10]
    extent=profile[:,12:13]/.56
    slow=sig((-2.25-extent)*3.)
    fade=sig((extent+2.38)*3.8)*sig((-extent-.27)*6.)
    first=(1.-fade)+fade*(.12+.60*k+.28*trust)
    amplitude=((.075+.925*check)*(.48+.52*trust)).pow(1.75)
    relax=sig(6.*(extent+2.4))*sig(-6.*(extent+.26))
    shift=((1.-familiarity)*(1.-inertia)*relax).clamp(0.,1.).sqrt()
    if style=="NoFamily":shift=relax.sqrt()
    if style=="NoGate":shift=0.*shift
    gate=(1.-shift)+shift*amplitude
    adv=(.26+check)*.5*(edge+lin)
    cue=branch*gate
    metric=torch.cat([.72*key,.62*strength,.53*c,.84*peak,.47*agree,
                      .34*agree2,.58*valid,.85*k,.64*trust,.84*first,
                      .56*diag[:,1:3],.48*diag[:,4:5],.32*state,
                      .16*profile,.91*mech,.37*clock],1)
    weight=sig(4.*(extent+2.53))*sig(6.*(-extent-.18))
    # Evidence preceding the generator-specific attenuation. Including
    # the final gate here would count the same prior twice in retrieval.
    first_gate=(1.-weight)+weight*amplitude
    metric=torch.cat((metric*.52,.75*check,.82*weight,.67*first_gate),1)
    metric=metric*(1.-.77*familiarity)*(1.-.88*slow)
    if style in ("NoDynamics","NoTest","OnlyNet","ProfileMetric"):
        metric=metric*0.
    return adv,cue,gate,metric


def combine(t,net,edge,lin,rate,flag,ratio,current,distant,style):
    adv,cue,gate,metric=identify(t,net,edge,lin,rate,flag,style)
    beta=torch.sigmoid(6.*(ratio.clamp_min(1.e-7).log()+1.94))
    if style=="NoScale":beta=1.+0.*beta
    if style in ("NoFlow","OnlyNet","NoLink"):adv=cue=0.*adv
    if style=="NoHeat":cue=cue*0.
    current=beta*adv+(1.-beta)*current
    distant=beta*cue+(1.-beta)*distant
    return current,distant,(1.-beta)+beta*gate,beta*metric
