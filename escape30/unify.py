"""A transported response law in a measurement-dependent subspace.

The predictive law lives on coordinates plus unresolved energy. A
mechanistic conditional distribution can enter this law, with both
its mean and its uncertainty. Every primary output, including that
of the high-confidence positive control, is a decision against the
same Euclidean loss on a single joint distribution.
"""
from functools import lru_cache
import numpy as np
import torch
from . import policy as P,coordinates as Z,decision as D,aperture
from .laws import rms,bound,cosine
from .pencil import direction,compose


@lru_cache(None)
def residual(mode="Thermal1Now"):
    rows=[]
    for setting in ({},{"epoch":None},{"point":True},{"reverse":True}):
        cov=aperture.solver(aperture.periodic(mode,**setting))[3]
        lam,v=np.linalg.eigh(cov)
        assert lam.min()>-1.e-8
        rows.append((4.*np.sqrt(np.maximum(lam,0.)))[:,None]*v.T)
    return torch.as_tensor(np.stack(rows),dtype=torch.double)


def arm(style):
    return {"Dephase":1,"Points":2,"FlipPeriod":3}.get(style,0)


def harmonize(laws,style):
    # Account for two plausible source profiles while using the
    # *same* history to integrate gain and pulse phase in each one.
    g,p,cycle,shot,rev,flat,sp,*other=laws
    assert sp.shape[1]==938
    if style in ("RawPath","Before"):
        band,back=sp[:,6:22],sp[:,22:38]
    else:
        band,back=sp[:,38:54],sp[:,54:70]
    ratio=sp[:,4:5]/.32-sp[:,1:2]/.53
    mu=((ratio-4.)*.24).sigmoid()
    if style=="Packet":mu=0.*mu
    if style in ("Ricker","Ray","Before"):mu=mu*0.+1.
    shot=shot+mu*(band-shot)
    rev=rev+mu*(back-rev)
    base=sp[:,:3]+mu*(sp[:,3:6]*sp.new_tensor([1.,.53/.32,1.])-sp[:,:3])
    sp=torch.cat([base,mu,sp[:,3:4],sp[:,70:71]],1)
    if style=="FlipPeriod":p=p.roll(-48,1)
    return (g,p,cycle,shot,rev,flat,sp,*other)


def bases(b,directions,period,style):
    # Rank-one alignment and a second view that separates spatial
    # scales. Each source is described in both of its own frames.
    basis,owner=P.represent()
    basis,owner=basis.to(b.device),owner.to(b.device)
    raw,g=Z.axes(b,basis,owner)
    main,rad=Z.axes(b,basis,torch.ones_like(owner[:,:1]))
    # The first direction of each anchor is invariant to sensor units.
    # Orthonormalize band contrasts in order, then auxiliary responses.
    prev=[main[:,0]]
    net,inc,col,k,h=directions.unbind(1)
    for j in (0,1,2):
        t=raw[:,j]*g[:,j:j+1]
        u,_=direction(t,.002,prev)
        prev.append(u)
    others=[net,k-h,inc,col]
    if style in ("Anchor","NoPrior"):others=[b*0.]*4
    if style=="NoShot":others[2]=inc*0.
    if style=="NoCap":others[3]=col*0.
    if style=="NoDrift":others[1]=others[3]=col*0.
    if style=="NoNet":others[0]=net*0.
    for t in others:
        u,_=direction(t,.008,prev)
        prev.append(u)
    if style in ("NoAperture","NoPrior"):period=period*0.
    u,_=direction(period,1.e-12,prev)
    prev.append(u)
    frame=torch.stack(prev,1)
    r=torch.cat([rad,b.new_zeros((len(b),len(prev)-1))],1)
    return frame,r,5


def prepare(fields,laws,style):
    fields=tuple(v.double()for v in fields)
    laws=harmonize(laws,style)
    choice,ev=compose(fields,laws,style)
    # Evidence for an unseen interior phase is weaker than evidence
    # for a time variation outside. Allow a learned local sensitivity
    # to drive turbulent conditions with no coherent translation.
    raw,net,mass,per,maps=choice
    phase,cap,slow,together,valid=ev.split(1,1)
    g=laws[0]
    t,lag,coh=g[:,2:5].split(1,1)
    sig=torch.sigmoid
    quiet=slow*(1.-together)*(1.-cap)*sig((g[:,9:10]-.53)*13.)
    uncertain=sig((.37-coh)*14.)*sig((lag-.48)*12.)
    # A signed projection on two complementary faces may be much
    # more reliable for an unresolved shear than a plume.
    fit,incident,column,k,h=maps.unbind(1)
    delta=.58*fit+.22*h
    if style in ("NoDrift","NoPrior","Fluids"):quiet=quiet*0.
    raw=raw+quiet*(delta-raw)
    # Two incompatible continuations. A coherent column must account
    # for the temperature texture at fixed depth as well as its change.
    # Favor a tangent-flow prior when only slow horizontal drift is
    # detected, retaining an alternative with a moving background.
    sc=laws[9]
    strength=sig(8.*(sc[:,:1]-.60))
    common=bound(sc[:,3:19]/g[:,:1],raw.new_tensor(2.6))
    if style in ("Rigid","NoJoint","NoCap","NoDrift","NoPrior"):common=column
    agree=cosine(common,column)
    motion=sig((lag-.54)*8.)
    dual=motion*fit*.40+.335*(column+common)
    concentration=sig((g[:,5:6]-1.85)*8.)
    if style in ("Rigid","NoCap","NoDrift","NoPrior"):dual=.71*column
    # The same posterior must explain the external tendency before
    # a very large unobserved ascent can be credible.
    dual=bound(dual,1.65*strength+.15)
    consensus=dual*(.16+.84*strength)
    broad=sig((g[:,9:10]-.194)*14.)*sig((lag-.8)*21.)*sig((t-.016)*85.)
    swell=.75*fit+.31*k+.25*h
    hot=(1.-together*concentration)
    targeting=cap*hot
    if style in ("NoCap","NoDrift","NoPrior","Fluids"):targeting=targeting*0.
    answer=consensus+broad*(swell-consensus)
    raw=raw+targeting*(answer-raw)
    # At a connected boundary, opposite sides constrain the long
    # coherent mode. Keep the sign of its extrapolated defect.
    antisym=sig((-g[:,11:12]-.62)*15.)*sig((.32-g[:,9:10])*16.)
    if style=="Symmetry":antisym=antisym*0.
    confidence=slow*(1.-(1.-together*concentration)*(1.-antisym))
    if style in ("NoDrift","NoPrior","Fluids"):confidence=confidence*0.
    raw=raw+confidence*(1.62*k+.42*h-raw)
    ev=torch.cat((ev,quiet,uncertain,targeting,confidence),1)
    choice=raw,net,mass,per,maps
    b,net,mass,period,directions=choice
    feat=P.describe(fields,laws,choice,style)
    signature=torch.cat([g[:,11:15]*.4,agree*.45,confidence,sc[:,22:23]*1.2],1)
    if style=="NoJoint":signature=signature.clone();signature[:,4]=0.;signature[:,-1]=0.
    if style in ("NoSignals","NoCap","NoDrift","NoPrior","Rigid"):signature=signature*0.
    feat=torch.cat([feat,signature],1)
    frame,r,n=bases(b,directions,period,style)
    e=ev
    if style=="NoSignals":e=e*0.
    g=laws[0]
    a=torch.cat((feat,.65*e,(g[:,5:6].log()*.72).clamp(-2.,2.)),1)
    return a,frame,r,n,*choice,ev


def fit(fields,laws,y,style="Model"):
    feat,frame,radius,n,b,v,mass,periodic,phys,ev=prepare(fields,laws,style)
    z=Z.coordinates(y.double()/laws[0][:,:1],frame)
    return feat,bound(z,z.new_tensor(20.)),radius


def refract(z,w,a,source,frame,n,ev,style):
    phase,cap,slow,together,valid,quiet,uncertain,targeting,confidence=ev.split(1,1)
    # Correct the displacement of the source proposal. Residuals in
    # auxiliary directions are attenuated without erasing their energy.
    shift=a[:,None]-source
    beta=(.67+.24*phase+.32*slow*together-.35*cap)[:,None]
    beta=beta*(1.-.77*quiet[:,None])
    beta=beta+targeting[:,None]*(.85-beta)
    beta=beta+confidence[:,None]*(.97-beta)
    if style=="Residual":beta=beta*0.+1.
    if style=="Absolute":beta=beta*0.
    out=z[:,:,:-1]+beta*shift
    # Learn the correlation between bands. Transport their components
    # perpendicular to the anchor in proportion to flank reliability.
    fine=.15+.85*slow*together
    if style=="Global":fine=fine*0.
    if style=="Bands":fine=fine*0.+1.
    difference=out[:,:,1:-n]
    first=torch.cat([out[:,:,:1],difference*fine[:,None]],2)
    aux=out[:,:,-n:]
    shrink=.38 if style!="Full" else 1.
    if style=="Anchor":shrink=0.
    # The final aperture direction is only a padding direction for
    # the empirical part, never infer its signed effect by analogy.
    contrast=aux[:,:,:-1]*shrink
    side=torch.cat([contrast,aux[:,:,-1:]*0.],2)
    noise=D.norm(torch.cat([difference*(1.-fine[:,None]**2).clamp_min(0.).sqrt(),
                            aux[:,:,:-1]*(1.-shrink**2)**.5,
                            aux[:,:,-1:],z[:,:,-1:]],2))
    if style=="DropNorm":noise=noise*0.
    y=torch.cat([first,side],2)
    # The reference circulation law is supported by an antisymmetric
    # profile. Avoid fitting offsets across regimes when the source
    # contribution violates that symmetry. Keep a radius in the risk.
    if style not in ("Full","Absolute","Residual"):
        mix=confidence[:,None]
        y=y+mix*(a[:,None]-y)
    return Z.cloud(torch.cat((y,noise[:,:,None]),2),frame)


def complete(z,w,frame,mass,period,laws,style):
    # Deterministic cubature exactly preserves the proposed mean and
    # conditional covariance, not all higher moments of a Gaussian.
    p=arm(style)
    basis=residual()[p].to(w.device)
    sigma=laws[2][:,9+p:10+p]/laws[0][:,:1]
    delta=sigma[:,None]*basis[None]
    h=torch.cat((period[:,None]+delta,period[:,None]-delta),1)
    dot=h@frame.transpose(1,2)
    ortho=D.norm(h-dot@frame)
    atom=torch.cat([dot,ortho[:,:,None]],2)
    # Stratified travel-time particles retain within-path energy
    # including uncertainty invisible in their mean. The aperture and
    # path hypotheses compete on the same observation vector.
    power=mass[:,3:4]
    sp=laws[6]
    raw=sp[:,74:].reshape(len(z),48,18)
    rate=laws[0][:,:1]
    path=raw[:,:,1:17]/rate[:,None]
    spread=raw[:,:,17]/rate
    weights=raw[:,:,0]
    live=weights.sum(1,keepdim=True)
    quality=torch.sigmoid((sp[:,70:71]-.951)*92.)
    own=torch.sigmoid((sp[:,4:5]/.32-sp[:,1:2]/.53-2.)*.205)
    power2=quality*own*(live>0.).to(own)
    if style in ("RawPath","Before","NoPrior","NoShot","Packet","Plane","Observe"):power2=power2*0.
    if style=="Reverse":path=path+(sp[:,54:70]-sp[:,38:54])[:,None]/rate[:,None]
    # Project onto the instantaneous local frame. Account for omitted
    # conditional noise in the mean-square distance of each local law.
    dot=path@frame.transpose(1,2)
    orth=D.norm(path-dot@frame)
    noise=(.18+.50*(1.-sp[:,73:74]))*D.norm(path)
    radius=(orth.square()+spread.square()+noise.square()).sqrt()
    packets=torch.cat([dot,radius[:,:,None]],2)
    if style=="DropNorm":packets[:,:,-1]=0.
    wt=weights/live.clamp_min(1.e-20)
    w=torch.cat((w*(1.-power)*(1.-power2),power.expand(-1,32)/32.,
                 wt*power2*(1.-power)),1)
    report=torch.cat((mass[:,:3]*(1.-power)*(1.-power2),power),1)
    report[:,1:2]+=power2*(1.-power)
    return torch.cat((z,atom,packets),1),w,report


def distrust(laws,ev,minsq,v,style,power):
    phase,cap,slow,together,valid,quiet,uncertain,targeting,confidence=ev.split(1,1)
    sig=torch.sigmoid
    far=sig((minsq-3.5)/1.25)
    scarce=sig((v-.068)*65.)
    rho=1.-(1.-far)*(1.-scarce)
    g=laws[0]
    t,lag,coh=g[:,2:5].split(1,1)
    link=laws[-2][:,5:6]
    bad=sig((.50-link)*24.)
    diffuse=sig((.53-coh)*15.)
    ease=sig((g[:,9:10]-.57)*12.)
    risky=bad*(.58+.42*diffuse)*sig((.60-t)*12.)
    alien=slow*(1.-valid)*ease
    objection=1.-(1.-risky)*(1.-alien)
    alpha=.006+(.093*rho+.33*objection*(1.-phase))*(1.-power)
    alpha=alpha+(1.-power)*(1.-phase)*((.53-alpha)*uncertain*.78)
    alpha=alpha*(1.-.78*targeting)
    if style=="NoTrust":alpha=alpha*0.
    if style=="Fixed":alpha=alpha*0.+.12
    if style=="Rough":alpha=alpha*0.+.24
    if style=="NoFlank":alpha=.008+.118*rho
    return alpha,rho


def transfer(fields,laws,lib,style="Model",temperature=.70,witness=False):
    feat,frame,a,n,b,net,mass,period,maps,ev=prepare(fields,laws,style)
    z,w,source,minsq,v=P.neighbors(feat,lib,style,temperature)
    z=refract(z,w,a,source,frame,n,ev,style)
    z,w,mass=complete(z,w,frame,mass,period,laws,style)
    zero=torch.zeros_like(z[:,0])
    alpha,rho=distrust(laws,ev,minsq,v,style,mass[:,3:4])
    point,gap=Z.solve(z,w,zero,alpha[:,0],niter=22)
    value,dist,threshold,margin=Z.objective(z,w,zero,point,alpha[:,0])
    slope=Z.recover(z,w,zero)[2]
    pred=Z.render(point,frame)
    mean=(z*w[:,:,None]).sum(1)
    alt=Z.render(mean,frame)
    y=pred
    direct=b+mass[:,3:4]*(period-b)
    if style=="Squared":y=alt
    if style=="Direct":y=direct
    if style=="Propagation":y=maps[:,1]
    if style=="Ray":y=laws[6][:,38:54]/laws[0][:,:1]
    if style=="Before":y=laws[6][:,6:22]/laws[0][:,:1]
    if style=="Aperture":y=period
    if style=="Convective":y=maps[:,2]
    if style=="Profile":y=laws[9][:,3:19]/laws[0][:,:1]
    if style=="Interpolate":y=maps[:,3]
    if style=="Linear":y=maps[:,4]
    info=P.stack((minsq,v,alpha,rho,slope[:,None],threshold[:,None],margin[:,None],gap[:,None]))
    r=laws[0][:,:1]
    ans=(y*r,pred*r,direct*r,alt*r,info,mass,maps*r[:,None])
    if witness:return ans+(z,w,frame,point)
    return ans
