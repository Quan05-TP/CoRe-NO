"""H290. Focused and unconstrained compact-source refinement.

Compare the same sparse priors and the same candidate computations.
Use the late sensor values themselves for nonlinear conditioning. All
variants share the predictor, trajectory indexing and clock candidates.
"""
import torch,numpy as np
from . import sources289 as a
from .design80 import ctr,rms
D=torch.double
NAMES=("Constrained","Regular","Unit","Three","Two","Static","Sparse","Initial","OneShot",
       "Matched","Average","Median","NoPenalty","Blend","Safety","Late","History","Minimax","Boundary",
       "FixedZero","Toroidal","Mirror","NoCheck","Soft")
FIELDS=("early","late","temporal","clock","cost","rate","loss","edge","order","amplitude",
        "spread","noise","physical","domain","novelty","precision")
VARIANTS=("fit","pulses","static","sparse")
TOL=1.e-6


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
        raw,err,ages,gap=a.lifting(p,edge,q.double())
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
            new=a.lifting(fit,edge,Q)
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


def decide(y,v,source):
    price=v[...,4]
    i=torch.arange(len(y),device=y.device)[:,None]
    j=torch.arange(2,device=y.device)[None]
    choice=price.argmin(2)
    best=y[i,j,choice]
    evidence=v[i,j,choice]
    def select(cost=price,keep=None):
        if keep is not None:cost=cost.masked_fill(~keep,1.e40)
        return y[i,j,cost.argmin(2)]
    def mix(power,limit=TOL):
        return ((-(price+limit).log()*power).softmax(2)[...,None]*y).sum(2)
    prior=v[...,12]
    edge=v[...,7]
    size=v[...,8]
    capped=best*(1.+(evidence[...,4:5]/.10).square()).reciprocal()
    good=price.amin(2,True)
    allowed=price<=good*2.+.0001
    dis=(y[:,:,:,None]-y[:,:,None]).norm(dim=-1)
    maxd=(dis*allowed[:,:,None]).amax(3)
    center=select(maxd,allowed)
    # The minimax medoid stays in the bank.
    pred=torch.stack((best,select(keep=prior==0),select(keep=prior==1),select(keep=size==3),
                      select(keep=size==2),select(keep=prior==2),select(keep=prior==3),
                      source[:,:,0],source[:,:,2],select(v[...,0]+v[...,1]+v[...,2]),
                      y.mean(2),y.median(2).values,select(v[...,15]),mix(5.),capped,
                      select(v[...,13]),select(v[...,0]),center,*[select(keep=edge==e)for e in range(4)],
                      select(v[...,0],(size==3)&(prior==0)),mix(1.,.0001)),2)
    assert pred.size(2)==len(NAMES)and evidence.size(2)==len(FIELDS)
    return pred,evidence


def solve(h,q,params,source):
    def case(h,q,v):
        return tuple(torch.cat(x,2)for x in zip(*[batch(h,q,v[:,j],k)for j,k in enumerate(a.g.EDGES)]))
    z=[case(x,y,p)for x,y,p in zip(h.split(10),q.split(10),params.split(10))]
    y,info=[torch.cat(a)for a in zip(*z)]
    out,t=decide(y,info,source)
    return out,t,y,info
