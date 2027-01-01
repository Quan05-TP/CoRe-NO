"""H296. Full signed changes, including the scalar offset. Reproduce H290. Focused and unconstrained compact-source refinement.

Compare the same sparse priors and the same candidate computations.
Use the late sensor values themselves for nonlinear conditioning. All
variants share the predictor, trajectory indexing and clock candidates.
"""
import torch,numpy as np
from . import sources289 as a
from .design80 import ctr,rms
D=torch.double
VARIANTS=("fit","pulses","static","sparse")
TOL=1.e-6


def lift(p,edge,q):
    _,cost,age,gap=a.lifting(p,edge,q)
    core=a.g.coords(p.device)[5]
    t=torch.arange(10.,19.,device=p.device,dtype=D)
    y=a.render(p,edge,t,core).diff(dim=1)
    # First difference index zero ends at frame 11.
    pred=y[torch.arange(len(p),device=p.device)[:,None],age.long()-11]
    return pred,cost,age,gap


def full_time(p,edge,obs,age,mode,steps):
    # All permitted measurements, including the observed 36 sites at t=0.
    ids,lo,hi,xy,late,core,clock=a.g.coords(p.device)
    _,z,ind,_,_=a.g.ph.layout.layout(64)
    zero=torch.as_tensor(z[z[:,2]==0,:2]+32,device=p.device)
    xy0=torch.cat((xy,zero,late),0)
    b=torch.arange(len(p),device=p.device)
    N=len(p)
    loc=torch.arange(75,device=p.device)+424
    R=torch.arange(19,device=p.device,dtype=D)
    t=age[:,None]+clock
    sep=torch.ones_like(obs)
    if mode=="sparse":
        # Drop one third of the last two sensor readings in this refinement.
        # Clock initialization has already used the whole packet.
        sep[:,3925::3]=0.
    sep[:,3916:]*=2.0
    weight=sep
    def model(x,gradient):
        # Reuse the 19 full time horizons. The memory required by the
        # gradients is bounded by a fixed small batch.
        def packet(v):
            y=v[:,:,:11]
            s=y[:,:,1:,:388].flatten(2,3)
            z0=y[:,:,0,388:424]
            z1=v.permute(0,2,3,1)[b[:,None],t,loc].transpose(1,2)
            return torch.cat((z0,s,z1),2)
        if not gradient:
            y=a.render(x,edge,R,xy0)
            return packet(y[:,None])[:,0]
        z,J=a.render(x,edge,R,xy0,True)
        return packet(z[:,None])[:,0],packet(J)
    damp=p.new_full((N,),.001)
    cost=p.new_full((N,),1.e30)
    best=p.clone()
    eye=torch.eye(p.size(1),device=p.device,dtype=D)
    limit=p.new_tensor([.3,.01]+[1.8,1.8,1.2,.28]*((p.size(1)-2)//4))
    unit=mode=="pulses"
    if unit:
        p=p.clone()
        p[:,5::4]=1.
    for it in range(steps+1):
        v,J=model(p,True)
        r=(obs-v)*weight
        risk=r.square().sum(1)
        update=risk<cost
        best=torch.where(update[:,None],p,best)
        cost=torch.minimum(cost,risk)
        if it==steps:break
        J=J*weight[:,None]
        if unit:J[:,5::4]=0.
        if mode=="static":J[:,:2]=0.
        mass=J.norm(dim=2).clamp_min(1.e-6)
        M=J/mass[:,:,None]
        damp=torch.where(update,damp*.32,damp*5.).clamp(.00000001,10.)
        S=M@M.mT+eye*damp[:,None,None]
        rhs=(M@r.unsqueeze(2))
        move=torch.linalg.solve(S,rhs).squeeze(2)/mass
        d=(move.abs()/limit).amax(1).clamp_min(1.)
        q=a.normalize(p+move/d[:,None])
        p=torch.where(update[:,None],q,.5*p+.5*best)
    return best,model(best,False)


def batch(h,q,theta,edge):
    ids,lo,hi,xy,late,core,clock=a.g.coords(h.device)
    _,z,ind,_,_=a.g.ph.layout.layout(64)
    zs=torch.as_tensor(ind[z[:,2]==0],device=h.device)
    r=h[:,ids].flatten(1)
    B=len(h)
    # Initial local models are estimated from the shared aperture.
    cases=a.full(h,theta,edge,order=4)
    obs=torch.cat((h[:,zs],r),1).double()
    candidate=torch.cat((obs[:,None].expand(-1,2,-1),q.double()),2).flatten(0,1)
    Q=q.double().flatten(0,1)[:,None]
    yall=[]
    info=[]
    for order,(p,_)in enumerate(cases,1):
        if order==1:continue
        raw,err,ages,gap=lift(p,edge,q.double())
        p=p.repeat_interleave(2,0)
        age=ages.flatten().long()
        for mode in VARIANTS:
            fit,v=full_time(p,edge,candidate,age,mode,9)
            w=v-candidate
            early=w[:,:3916].norm(dim=1)/candidate[:,:3916].norm(dim=1).clamp_min(1.e-8)
            late0=w[:,3916:]
            late1=candidate[:,3916:]
            frac=lambda x,y:x.norm(dim=1)/y.norm(dim=1).clamp_min(1.e-8)
            late=frac(late0,late1)
            delta=frac(late0[:,hi]-late0[:,lo],late1[:,hi]-late1[:,lo])
            new=lift(fit,edge,Q)
            actual=new[2].flatten()
            # Recompute all scores if conditioning reveals a better age.
            jump=actual!=age
            packet=torch.where(jump,new[1].flatten(),.55*late+.45*delta)
            amps=fit[:,5::4]
            ampl=(amps-1.).abs().mean(1)
            regular=early+packet
            # Explicit weak complexity term sets the floor on selecting
            # an extra source when H289 already fits the early data.
            penalty=TOL*order+TOL*(mode!="pulses")*2.
            support=regular+penalty
            mag=(new[0][:,0]-raw.flatten(0,1)).norm(dim=1)
            sharp=new[3].flatten()
            diagnostic=torch.stack((early,late,delta,actual,support,fit[:,0],fit[:,1],
                       0.*early+a.g.EDGES.index(edge),0.*early+order,ampl,mag,sharp,
                       0.*early+VARIANTS.index(mode),packet,jump.double(),regular),1)
            yall.append(new[0][:,0].unflatten(0,(B,2)))
            info.append(diagnostic.unflatten(0,(B,2)))
    return torch.stack(yall,2),torch.stack(info,2)



NAMES=("History","Evident","Robust","Tight","Weighted","Physical","Medoid","Early",
       "Unit","Regular","Half","Mean","TightFull","BallFull","WeightedFull","HistoryFull")
FIELDS=("alignment","pred_diff","shape_gap","level","residual","candidates","clock","rate")


def decide(y,z,original,base):
    from . import cone291 as m
    ix=torch.arange(len(y),device=y.device)[:,None]
    jj=torch.arange(2,device=y.device)[None]
    price=z[...,4]
    err=z[...,0]
    def pick(p):return y[ix,jj,p.argmin(2)]
    history=pick(err)
    best=pick(price)
    weight=(-(price+.00001).log()*3.).softmax(2)
    avg=(weight[...,None]*y).sum(2)
    d=(y[:,:,:,None]-y[:,:,None]).norm(dim=4)
    mask=price<=price.amin(2,True)*1.45+.00002
    medoid=pick(d.masked_fill(~mask[:,:,None],0.).amax(3).masked_fill(~mask,torch.inf))
    pulse=pick(price.masked_fill(z[...,12]!=1,torch.inf))
    def zc(ix,t):return base[:,:,ix]+t.mean(2,True)
    def center(band):
        return m.region(y.flatten(0,1),price.flatten(0,1),*band)[0].unflatten(0,(-1,2))
    ball=center(m.BANDS[0])
    tight=center(m.BANDS[2])
    p=torch.stack([zc(11,history),zc(11,best),zc(1,best),zc(11,tight),zc(11,avg),best,medoid,
                   zc(1,history),pulse,zc(0,best),.5*best,best.mean(2,True).expand_as(best),
                   tight,ball,avg,history],2)
    gap=(ctr(y)-original).abs().amax((2,3))
    torch.testing.assert_close(ctr(y),original,atol=1.e-8,rtol=1.e-7)
    torch.testing.assert_close(ctr(best),base[:,:,8],atol=1.e-8,rtol=1.e-7)
    state=z[ix,jj,price.argmin(2)]
    info=torch.stack([gap,(ctr(best)-base[:,:,8]).norm(dim=2),(ctr(p[:,:,3])-base[:,:,11]).norm(dim=2),
                  best.mean(2),price.amin(2),mask.sum(2),state[:,:,3],state[:,:,5]],2)
    return p,info


def solve(h,q,params,original,base):
    def case(h,q,v):
        return tuple(torch.cat(x,2)for x in zip(*[batch(h,q,v[:,j],k)for j,k in enumerate(a.g.EDGES)]))
    z=[case(x,y,p)for x,y,p in zip(h.split(10),q.split(10),params.split(10))]
    y,info=[torch.cat(a0)for a0 in zip(*z)]
    out,t=decide(y,info,original,base)
    return out,t,y,info
