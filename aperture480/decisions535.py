"""Counterfactual action errors and convex aggregation of response estimates.

Every candidate is available for every method. The decision is one distribution
per band and spatial cell. The proposal uses the same additive neural prior in
all arms. A training target may affect losses but is excluded from the update.
"""
import torch
from torch.nn import functional as F
from contrasts522 import Fusion,components,cell,tile
from structure514 import objectives

POLICIES=('value','value-free','value-local','value-direct','value-swap','value-first','value-hard','value-probe')

def geometry(delta):
    # b x band x action x cellrow x cellcol. The last action is the anchor.
    u=components(delta)
    a,b,c=u.unbind(2)
    uu,vv,ww,uv,vw,uw=cell(torch.cat((a*a,b*b,c*c,a*b,b*c,a*c),1)).chunk(6,1)
    g=torch.stack((uu,uv,uw,uv,vv,vw,uw,vw,ww),2).unflatten(2,(3,3))
    diag=torch.stack((uu,vv,ww),2)
    # Sum of the three squared norms upper-bounds the spectral norm of G.
    s=diag.sum(2,keepdim=True)+.000003
    return u,diag,g,s

def distribute(x):
    # Include the reference action as the fourth logit. Never force an update.
    return torch.cat((x,torch.zeros_like(x[:,:,:1])),2).softmax(2)[:,:,:3]

def weights(g,diag,s,adv,mode,iters=5):
    # Solve the entropy-regularized simplex problem by exponentiated updates.
    # The smooth part has gradient 2 G p - diag(G) - advantage.
    # Scaling by s limits its curvature for every example. For t=0 start
    # uniformly, retaining zero logit for the anchor throughout.
    b=adv+diag/s
    if mode=='value-direct':
        return distribute(adv*4.)
    if mode=='value-hard':
        return distribute(adv*24.)
    if mode=='value-local':
        return distribute(b*4.)
    rate=.85
    ent=.09
    logit=torch.zeros_like(adv)
    M=(2.*g/s.unsqueeze(2)).detach()
    for step in range(iters):
        p=distribute(logit)
        grad=b-(M*p.unsqueeze(2)).sum(3)
        logit=(logit+rate*grad)/(1.+rate*ent)
    return distribute(logit)

def update(anchor,delta,net,target,mode):
    prior=.16*net[:,0]
    proposal=anchor+prior
    # Condition the intervention value on the *post-prior* prediction.
    # The geometry is entirely observable and common to all decisions.
    u,diag,g,s=geometry(delta)
    v=cell(net[:,3:12]).unflatten(1,(3,3))
    # Smaller denominators for big changes would encourage unbounded
    # values near a null direction. Trace scaling and damping avoid this.
    pred=2.*torch.tanh(v*.5)
    reg=0.
    if target is not None and mode!='value-free':
        base=anchor if mode=='value-first' else proposal.detach()
        e=components((target-base)[:,None])
        b=cell((e*u).flatten(1,2)).unflatten(1,(3,3))
        actual=(2.*b-diag)/s
        # Squared risk is a proper objective for the normalized mean.
        reg=(pred-actual).square().mean()
    if mode=='value-swap':pred=pred.roll((9,13),(-1,-2))
    if mode=='value-first':
        # Estimate gain against the initial anchor. Subtract the observable
        # cross term required to account for the learned prior.
        corr=components(prior.detach()[:,None])
        cross=cell((corr*u).flatten(1,2)).unflatten(1,(3,3))
        pred=pred-2.*cross/s
    p=weights(g,diag,s,pred,mode)
    motion=tile(p.flatten(1,2)).reshape_as(u)
    z=(motion*u).sum((1,2))
    if mode=='value-probe':z=z*0.
    return proposal+z,reg

class Decision(Fusion):
    def __init__(self,mode,width=48,depth=2):
        assert mode in POLICIES
        super().__init__('stack',width,depth)
        self.policy=mode
    def reconstruct(self,x,target=None):
        h,aux=x
        design,z,d=self.assemble(h,aux)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
            u=self.net(design.contiguous(memory_format=torch.channels_last))
        p,reg=update(z,d,u,target,self.policy)
        return (p,u[:,1].clamp(-7.,5.),u[:,2].clamp(-7.,5.)),reg
