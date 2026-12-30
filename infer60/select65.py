"""Transported profiles as an observation-dependent distribution on internal change.

Only the 75 purchased values enter the operator. All projection maps are
computed from the measurement addresses. They are independent of any archive.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import j0
from reach53.aperture import GAPS,design,CORE
from reach53.gradient import Gradient,instruments
from reach53.operator import dense
from reach53.origin import target
from reach53.frames import objective_pair,risk
from reach53.frontier import centered

PRIMARY="ProfileMedian"
TRAIN=(PRIMARY,"NoTransport","NoSpread","NoEnergyScore","NoOrigin","LawMean","NoDelay","NoPhysics")
SPEEDS=(.24,1.5,4.9)
WIDTHS=(2.6,9.5)
FAMILIES=tuple((0,l,s,2*np.pi*j/8.)for l in WIDTHS for s in SPEEDS for j in range(8))+tuple(
          (k,l,0.,0.)for k in (1,2)for l in (1.8,3.6,8.,23.))
K=len(FAMILIES)
EVIDENCE=9
AUX=10
ANCHORS=5
CHANNELS=("gain","risk","from_null","null","disagreement","transport","concentration","saturation",
          "mean_speed","speed_spread","movement","front_energy","change","agreement","magnitude",
          "potential","missed","stopping")
TRAINED=TRAIN


def system(g,action):
    plan=design(g)[action]
    # Use the actual paid times. The asymmetric landmark is useful when
    # present. Subtract a single constant across all time and position.
    ext=plan.copy().astype("d")
    latent=np.array([(i,j,t)for t in (-1,0)for i,j in CORE],dtype="d")
    u=np.vstack((ext,latent))
    p=u[:,:2]+.5
    t=u[:,2]
    mat=[]
    z=p[:,None,:]-p[None,:,:]
    d=t[:,None]-t[None,:]
    norm2=(z*z).sum(2)
    for k,l,v,a in FAMILIES:
        if k==0:
            # Narrow along the direction of travel, broad across it.
            longitudinal=z@np.array([np.cos(a),np.sin(a)])
            lateral=z@np.array([-np.sin(a),np.cos(a)])
            r=(longitudinal-v*d)/l
            cov=np.exp(-.5*(r*r+(lateral/(4*l+9))**2+.012*d*d))
        else:
            spatial=np.exp(-.5*norm2/l**2)if k==1 else j0(np.sqrt(norm2)/l)
            cov=spatial*np.exp(-.035*d*d)
        mat.append(cov)
    cov=np.stack(mat)
    target_map=np.concatenate((np.zeros((16,75)),-np.eye(16),np.eye(16)),1)
    target_map-=target_map.mean(0)
    kernel=cov[:,:75,:75]+.00045*np.eye(75)
    inv=np.linalg.inv(kernel)
    c=inv.sum(1)
    prec=inv-c[:,:,None]*c[:,None,:]/c.sum(-1)[:,None,None]
    read=target_map@cov[:,:,:75]@prec
    cond=target_map@cov@target_map.T-read@cov[:,:75]@target_map.T
    std=np.trace(cond,axis1=1,axis2=2)/16.
    assert np.max(np.abs(read.sum(2)))<1.e-7 and std.min()>-1.e-8
    # Leave-one-site-out residuals at 8 last-time pilot sites, all within
    # the paid observation set. No access to the hidden query at inference.
    sel=np.arange(18,26)
    loo=prec[:,sel]/prec[:,sel,sel][:,:,None]
    logdet=np.linalg.slogdet(kernel)[1]+np.log(c.sum(1))
    # Include the conditional core deviation and measured design log volume.
    family=np.array([[k==0,k==1,k==2,np.log(l/5.),v/5.] for k,l,v,a in FAMILIES])
    extra=np.column_stack([family,np.sqrt(std.clip(min=0.)),logdet/75.])
    return np.concatenate((read,loo),axis=1).reshape(-1,75).T,extra


def magnitude(x):
    return ((x*x).mean(-1)+1.e-12).sqrt()


def distance(x,y):
    # Smooth the norm at collisions. Direct differences in the deployed
    # objective. The Gram formula is only used in the training energy score.
    return magnitude(x-y)


def distances(x):
    a=(x*x).mean(-1)
    q=torch.bmm(x,x.transpose(1,2))/x.size(2)
    return (a[:,None]+a[:,:,None]-2.*q).clamp_min(1.e-12).sqrt()


def step(atoms,w,initial,N=5):
    x=initial
    for _ in range(N):
        b=w/distance(atoms,x[:,None])
        x=torch.bmm((b/b.sum(1,True).clamp_min(1.e-20))[:,None],atoms).squeeze(1)
    return x


def potential(atoms,w,u):
    return (w*distance(atoms,u[:,None])).sum(1)


def objective_energy(atoms,w,y,spread=True):
    d=(w*distance(atoms,y[:,None])).sum(1)
    if spread:
        d=d-.5*(w*torch.bmm(distances(atoms),w[:,:,None]).squeeze(2)).sum(1)
    return d


class Law(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in TRAIN
        self.name=name
        self.base=Gradient("Gradient")
        charts=[system(g,j)for g in GAPS for j in range(6)]
        for k,item in zip(("maps","info"),zip(*charts)):
            self.register_buffer(k,torch.as_tensor(np.stack(item),dtype=torch.float32),persistent=False)
        # Replace the history with copies of the latest measurement at
        # the same location for the delay ablation, never across locations.
        last=[]
        for g in GAPS:
            for layout in design(g):
                last.append([int(np.flatnonzero((layout[:,2]==0)&
                    (layout[:,:2]==q[:2]).all(1))[0]) for q in layout])
        self.register_buffer("last",torch.tensor(last,dtype=torch.long),persistent=False)
        self.features=dense(7+EVIDENCE+AUX,64,48)
        self.paths=dense(96+AUX,80,3)
        self.context=dense(96+AUX,96,ANCHORS)
        self.final=dense(96+AUX,96,3)

    def path(self,p):
        dc,init,base,scale,unit,logits,u=self.base.path(p)
        unit=unit.clamp_min(1.e-15)
        pcode=p[:,75].long()
        plane,*metrics=instruments(p,self.base.banks)
        anchor=centered(base.detach()/unit)
        gradient=centered(plane/unit)
        first=centered(init.detach()/unit)
        now=p[:,:75]
        if self.name=="NoDelay":
            # Strip all temporal contrast from the auxiliary input. Replayed
            # features still retain timing through the H53 branch.
            now=now.gather(1,self.last.index_select(0,pcode))
        h=centered(now)/unit
        op=self.maps.index_select(0,pcode)
        signals=torch.bmm(h[:,None],op).view(-1,K,24)
        response=centered(centered(signals[:,:,:16]).clamp(-40.,40.))
        attributes=self.info.index_select(0,pcode)
        if self.name=="NoPhysics":
            response=response*0.
            signals=signals*0.
        if self.name=="NoTransport":
            response=response*(1.-attributes[:,:,:1])
            signals=signals*(1.-attributes[:,:,:1])
        resid=magnitude(signals[:,:,16:])
        level=p[:,:27].reshape(-1,3,9)
        a,b=level.diff(dim=1).unbind(1)
        acc=centered((b-a)/unit)
        vel=centered(b/unit)
        def lognorm(z):return magnitude(z).log1p()[:,None]
        context=torch.cat((torch.cat(metrics,1).log1p(),lognorm(acc),lognorm(vel),
            lognorm(first),lognorm(anchor),(p[:,75:76]//6)/2.,(p[:,75:76]%6)/5.),1)
        size=magnitude(response)
        def cos(z):
            return (response*z[:,None]).mean(2)/(size*magnitude(z)[:,None]).clamp_min(1.e-10)
        evidence=torch.stack([resid.log1p(),(resid/(resid.amin(1,True)+.003)).log1p(),
             size.log1p(),cos(first),cos(anchor),cos(gradient),
             distance(response,first[:,None]).log1p(),distance(response,anchor[:,None]).log1p(),
             distance(response,gradient[:,None]).log1p()],2)
        inputs=torch.cat((attributes,evidence,context[:,None].expand(-1,K,-1)),2)
        z=self.features(inputs.clamp(-18.,18.))
        summary=torch.cat((z.mean(1),z.amax(1),context),1)
        raw,sign,damp=self.paths(torch.cat((z,summary[:,None,48:].expand(-1,K,-1)),2)).unbind(2)
        signed=torch.cat([raw+F.logsigmoid(sign+2.),raw+F.logsigmoid(-sign-2.)],1)-np.log(K)
        hide=(attributes[:,:,0]>.5)if self.name=="NoTransport" else None
        if hide is not None:signed=signed.masked_fill(torch.cat([hide,hide],1),-1.e4)
        if self.name=="NoPhysics":signed=signed*0.-1.e4
        candidate=response*(1.+damp.tanh())[:,:,None]
        nonparam=torch.cat((candidate,-candidate),1)
        extras=torch.stack([0.*anchor,anchor,first,gradient,-first],1)
        extra=self.context(summary)
        if self.name=="NoOrigin":extra=torch.cat((extra[:,:1]*0.-1.e4,extra[:,1:]),1)
        w=torch.cat([extra,signed],1).softmax(1)
        atoms=torch.cat((extras,nonparam),1)
        mean=torch.bmm(w[:,None],atoms).squeeze(1)
        median=step(atoms,w,mean)
        if self.name=="LawMean":median=mean
        # Learn an explicit probability of a beneficial move from flat and
        # the corresponding error-mass fraction, from synthetic labels only.
        decision=self.final(summary)
        cover=decision[:,0].sigmoid()
        # Capped-mass weighted fraction of truth in (truth + error).
        value=decision[:,1].sigmoid()
        gate=torch.sigmoid(18.*(value-.50)+decision[:,2])
        result=centered(gate[:,None]*median)
        return dict(dc=dc,scale=scale,unit=unit,init=init,base=base,logits=logits,u=u,atoms=atoms,
          w=w,estimate=result,context=summary,cover=cover,value=value,decision=decision,
          start=mean,median=median,gate=gate,attributes=attributes,external=resid)

    def forward(self,p):
        z=self.path(p)
        return z["dc"]+z["estimate"]*z["unit"]

    def paired_loss(self,row):
        z=self.path(row[:,:77])
        y=row[:,77:]
        unit,dc=z["unit"],z["dc"]
        label,_=objective_pair(y,dc/unit,unit)
        def loss(f):
            _,out=objective_pair(y,(dc+f)/unit,unit)
            return .8*risk(centered(label),centered(out))+.2*risk(label,out)
        prob,angle=target(y,z["scale"],self.base.r)
        nll=-(prob*z["logits"].log_softmax(-1)).sum(1)
        angular=((z["u"]-angle[:,None]).square().mean(2)*prob[:,1:]).sum(1)
        common=.45*loss(z["init"])+.55*loss(z["base"])+.045*nll+.15*angular
        measure=centered(y)/unit
        atom=objective_energy(z["atoms"],z["w"],measure.clamp(-20.,20.),self.name!="NoSpread")
        with torch.no_grad():
            base=magnitude(measure)
            err=distance(z["median"],measure)
            hit=(err<base).float()
            mass=(base+err).clamp_min(1.e-8)
            q=base/mass
        logits=z["decision"]
        aux=F.binary_cross_entropy_with_logits(logits[:,0],hit,reduction="none")
        cal=F.binary_cross_entropy_with_logits(logits[:,1],q,reduction="none")*mass.clamp(max=4.)
        strength=0. if self.name=="NoEnergyScore"else .22
        last=loss(z["estimate"]*unit)+.1*loss(z["median"]*unit)+strength*atom+.025*aux+.08*cal
        return (.48*common+.52*last).mean()


def operator(name):
    return Law(name)
