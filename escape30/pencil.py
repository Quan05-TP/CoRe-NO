"""Transfer a joint conditional law on an adaptive orthogonal frame.

Construct a small basis supported on the query's candidate directions.
Remove orientation degrees of freedom in the source by decomposing its
target in its own corresponding basis. Learn the *joint* distribution
of those coefficients and the discarded norm. The basis and its signs
depend only on exterior measurements and the source-fitted reader.
"""
import torch
from . import policy as P,decision as D


def direction(v,base,earlier):
    # Two passes to preserve orthogonality of nearly co-linear signals.
    # Zero columns are allowed. Their unknown coordinates move into
    # unresolved energy at prediction. Avoid unstable arbitrary rotations.
    size=D.norm(v)[:,None]
    h=v
    if earlier:
        m=torch.stack(earlier,1)
        for _ in range(2):
            h=h-((m*h[:,None]).sum(2,keepdim=True)*m).sum(1)
    q=D.norm(h)[:,None]
    ok=q>base
    s=q/size.clamp_min(1.e-24)
    return h*ok/torch.where(ok,q,torch.ones_like(q)),s


def compose(fields,laws,style):
    proposal,net,mass,spectral,maps=P.weights(fields,laws,style)
    ge,per,cycle,shot,rev,flat,sp,plume,rigid,sc,local,bridge,locked,flank,proof=laws
    r,s,t,lag,coh,peak,recent,noise,aa,spatial,hot,grad,agree,hor,dis=ge.split(1,1)
    fit,incident,column,k,h=maps.unbind(1)
    sig=torch.sigmoid
    impulse=mass[:,1:2]
    cold=mass[:,2:3]
    phase=sig((sp[:,:1]-.65)*23.)*sig((t-.63)*12.)*sig((.455-lag)*13.)
    if sp.size(1)>3:
        confident=sp[:,3:4]*sig((sp[:,4:5]-.853)*39.)*sig((t-.63)*13.)
        phase=1.-(1.-phase)*(1.-confident)
    strat=sig((hot-1.41)*8.)*sig((.46-spatial)*11.)*sig((.17-t)*28.)
    smooth=sig((lag-.69)*14.)*sig((.135-t)*34.)
    together=sig((flank[:,4:5]-.43)*21.)*sig((flank[:,5:6]-.69)*18.)
    # A difference between neighboring short times can be strong
    # evidence for motion without resolving the direction in the gap.
    regular=sig((flank[:,5:6]-.535)*19.)*sig((coh-.50)*11.)
    if style=="NoFlank":
        together=together*0.+.2
        regular=regular*0.+.5
    if style in ("NoDrift","NoPrior"):smooth=strat=together=smooth*0.
    if style in ("NoCap","NoPrior"):strat=strat*0.
    if style in ("NoShot","NoPrior"):phase=phase*0.
    coherent=k*1.58+h*.40
    swirl=(.27+.81*regular)*k+.51*h
    cell=swirl+(coherent-swirl)*together
    # When flank transfer is poor, identifiable plumes compete with
    # background transport in the same conditional distribution.
    prob=strat*(1.-together)
    flow=cell+prob*(.71*column+.06*cell-cell)
    if style=="FlatWeights":
        ans=proposal
    else:
        prior=fit
        d=torch.maximum(smooth,prob)
        mix=prior+(.97*d)*(flow-prior)
        ans=mix+phase*(incident-mix)
        mass=torch.cat(((1.-phase)*(1.-d),phase,(1.-phase)*d,mass[:,3:4]),1)
    if style=="NoNet":
        ans=ans+0.*net
    extra=torch.cat([phase,prob,smooth,together,regular],1)
    return (ans,net,mass,spectral,maps),extra
