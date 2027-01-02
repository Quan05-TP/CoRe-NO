"""Independent alternatives, propagated residuals and matched iterative controls.

Every arm receives exactly the same 20 maps, 13 calibration statistics,
and full auto-corrected receiver history. Feeding a competing propagation
response has to help beyond the same information available to an unrolled
primal-dual network. Convolutions see identical tensor shapes in each arm.
"""
import math,torch
from torch import nn
from torch.nn import functional as F
from restoration import Restore
from unroll515 import Sensor
from contrasts522 import components,cell,target_moment,stats,solve,image
from structure514 import objectives

KINDS=('full-lpd','full-plpd','full-corrected','path','path-aux','path-swap',
       'path-free','path-logits','path-fixed','path-every')

def core_features(h,z):
    b=len(h)
    t=h[:,:16].reshape(b,4,4,256,256)
    first,early,last,residual=t.unbind(2)
    fixed=last[:,3]
    w=(h[:,16:]-first[:,3:4])*10.
    selected=torch.cat([z[:,:4],z[:,8:12]],1)
    core=torch.cat((last*5.,(early-last)*20.,(first-last)*14.,residual*35.,w),1)
    return fixed,last,core,selected

def bridge(alternates,proposal,witness,out,target,mode):
    # Account for the part of the prior update already close to the target.
    # Contrast corrections are computed relative to the free proposal.
    # Detach feature geometry to avoid a trivial rescaling of the directions.
    base=proposal.detach()
    # Differences between timing, uncorrected and filter trajectories.
    drift=alternates[:,:3]-alternates[:,3:]
    # Fixed scale directions for the two principal competing propagation
    # effects, plus the current data-consistency direction.
    d=torch.stack((drift[:,0]-drift[:,1],drift[:,2]-drift[:,0],witness.detach()),1)
    parts=components(d)
    scale,gram=stats(parts)
    b=cell(out[:,7:16]).unflatten(1,(3,3))*.025
    delta=0.
    if target is not None and mode not in ('path-free','path-logits'):
        truth=target_moment(parts,target-base)/scale
        delta=((b-truth)/.025).square().mean()
    if mode=='path-swap':b=b.roll((9,13),(-1,-2))
    if mode=='path-logits':
        w=1.5*torch.tanh(b/.04)
    else:
        # Solve the normalized moment system with SPD damping, retaining
        # sign and geometry of corrections. The cap suppresses near-null modes.
        w=solve(gram,b*scale)
        w=2.5*torch.tanh(w/2.5)
    q=image(parts,w)
    if mode=='path-aux':q=q*0.
    return proposal+q,delta

class Feedback(nn.Module):
    def __init__(self,op,mode,scale,width=40,steps=2):
        super().__init__()
        assert mode in KINDS
        self.op=op
        self.mode=mode
        self.scale=scale
        self.depth=steps
        self.encoding=nn.ModuleList([Restore(40,width,16,1)for _ in range(steps)])
        self.dual=nn.ModuleList([Sensor()for _ in range(steps)])
        a=torch.linspace(-1.,1.,256)
        s,t=torch.meshgrid(a,a,indexing='ij')
        self.register_buffer('coord',torch.stack((s,t,s*s+t*t,s*t))[None],persistent=False)

    def compute(self,h,features,y,target=None):
        anchor,last,core,aux=core_features(h,features)
        B=len(h)
        z=anchor
        state=h.new_zeros(B,4,256,256)
        scale=self.scale
        dual=y.new_zeros(B,8,32,y.shape[1]//64)
        prev=torch.zeros_like(y)
        static=torch.cat((core,self.coord.expand(B,-1,-1,-1),aux[:,:,None,None].expand(-1,-1,256,256)),1)
        reg=0.
        for k in range(self.depth):
            obs=z.flatten(1)@self.op.A.T
            difference=(y-obs)/scale
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
                correction=self.dual[k](y/scale,obs/scale,difference,prev,dual)
            dual=(dual+correction).clamp(-8.,8.)
            prev=difference
            raw=y-obs
            adj=raw+scale*dual[:,:2].permute(0,2,3,1).reshape(B,-1)
            if self.mode=='full-plpd':
                back=(adj@self.op.P).view_as(z)*25.
            else:back=(adj@self.op.A).view_as(z)*4.
            step=torch.stack((z*5.,(z-anchor)*14.,back,(z-h[:,12])*10.),1)
            design=torch.cat((static,state,step),1).clamp(-10.,10.)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
                u=self.encoding[k](design.contiguous(memory_format=torch.channels_last))
            state=(state+u[:,1:5]).clamp(-6.,6.)
            proposal=z+.12*u[:,0]
            if self.mode=='full-corrected':
                known=self.op.update(proposal.flatten(1),y).view_as(z)
                z=proposal+(known-proposal)*state[:,0].sigmoid()
            elif self.mode.startswith('path') and (k==self.depth-1 or self.mode=='path-every'):
                # The ridge motion of the proposal is dependent on the
                # proposal. Recompute exactly and stop its geometric gradient.
                with torch.no_grad():
                    v=proposal.detach().flatten(1)
                    direction=h[:,15] if self.mode=='path-fixed' else ((y-v@self.op.A.T)@self.op.P).view_as(z)
                z,penalty=bridge(last,proposal,direction,u,target,self.mode)
                reg=reg+penalty
            else:z=proposal
            z=z.clamp(-.15,1.15)
        return (z,u[:,5].clamp(-7.,5.),u[:,6].clamp(-7.,5.)),reg

    def forward(self,q):
        h,v=q
        return self.compute(h,v[:,:13],v[:,13:].contiguous())[0]

    def loss(self,q,target,uncertainty,coefficient):
        h,v=q
        pred,reg=self.compute(h,v[:,:13],v[:,13:].contiguous(),target)
        obj,err,risk=objectives(pred,target,uncertainty)
        return obj+coefficient*reg,err,risk
