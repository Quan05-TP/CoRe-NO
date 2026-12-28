"""Additional paired-budget controls. No changes to the reserved contest."""
import torch
from torch import nn
from .frames import Reader,objective_pair,risk
from .operator import dense
from .actions import Paired

READOUT=("PatchTeacher","PatchDirect")
CHOOSER=("Expected","Endpoint","Ranked","Regret")


class Latent(Reader):
    """Same observed pathway and full-view target encoder in both arms.

    In PatchTeacher, jointly decode the complete source increment and the
    observation-conditioned representation. Predict the detached complete
    representation. PatchDirect keeps the same deployment graph.
    """
    def __init__(self,method,d=192,m=64):
        super().__init__()
        assert method in READOUT
        self.method=method
        self.exterior=nn.Linear(513,d,bias=False)
        self.near=nn.Linear(36,d,bias=False)
        self.meta=dense(2*d+79,256,d)
        self.mix=dense(2*d,256,d)
        self.move=nn.Linear(d,d,bias=False)
        self.z=nn.Linear(d*2,m,bias=False)
        self.predict=nn.Linear(m,m,bias=False)
        self.gate=dense(d,m,m)
        self.attention=nn.Linear(d,48)
        self.teacher=nn.Sequential(nn.Linear(48,192),nn.LayerNorm(192),nn.SiLU(),
                                   nn.Linear(192,m,bias=False))
        self.decode=nn.Sequential(nn.Linear(m,192),nn.SiLU(),nn.Linear(192,48))
        self.register_buffer("front_order",self.public.back.argsort(1),persistent=False)

    def emit(self,x):
        pos,neg=self.decode(torch.cat((x,-x),0)).chunk(2)
        return .5*(pos-neg)

    def propose(self,packet,valid=None):
        z,m,code,t,s=self.public(packet,valid)
        x,g,edge,front=self.public.orient(z,m,code,t)
        v=self.exterior(torch.cat((x,edge),2))
        a=self.near(front)
        h=self.meta(torch.cat([(a*v).asinh(),v.square().log1p(),g],-1))
        h=h+self.mix(torch.cat([h,h.mean(1,True).expand_as(h)],2))
        o=v+self.move(v)*h.tanh()
        state=self.z(torch.cat((o,a),2))
        out=state+self.predict(state)*self.gate(h).tanh()
        pred=self.emit(out).reshape(len(x),8,3,16)
        vote=self.attention(h).view_as(pred)
        y=(self.public.undo(pred)*self.public.undo(vote).softmax(1)).sum(1)
        return y,s,out

    def estimate(self,packet,valid=None):
        pred,s,_=self.propose(packet,valid)
        return pred,s,None

    def fitted_components(self,packet,labels):
        pred,s,z=self.propose(packet)
        # Use the same supervision and bounded inverse scale as all readers.
        y,_=objective_pair(labels,pred,s)
        targets=y[:,None].expand(-1,8,-1,-1).gather(
            3,self.front_order[None,:,None].expand(len(y),-1,3,-1))
        full=targets.flatten(2)
        a,b=self.teacher(torch.cat([full,-full],0)).chunk(2)
        code=.5*(a-b)
        decoded=self.emit(code).view_as(targets)
        alignment=(z-code.detach()).square().mean()
        reconstruction=risk(decoded,targets).mean()
        std=(code.square().mean((0,1))+1.e-4).sqrt()
        variance=(.35-std).relu().square().mean()
        extra=.12*alignment+.12*reconstruction+.025*variance
        if self.method=="PatchDirect":extra=extra*0.
        return pred,s,None,pred,extra


class PolicyControl(Paired):
    """One-shot finite-action policy objectives with a common representation."""
    def __init__(self,method):
        assert method in CHOOSER
        super().__init__("NoPairs"if method=="Endpoint"else"Paired")
        self.objective=method

    def loss(self,batch):
        features=batch[:,1:-47]
        cost=batch[:,-47:-2]
        scale=batch[:,-1:].clamp_min(.0001)
        z=self(batch[:,0].long(),features)
        # The exact expectation for a finite categorical policy is the
        # one-step policy gradient summed over all actions. No sampled PPO.
        centered=cost-cost.mean(1,True)
        advantage=(-centered/scale).clamp(-1.5,1.5)*50.
        logp=z.log_softmax(1)
        if self.objective in ("Expected","Endpoint"):
            prob=logp.exp()
            return (prob*(.1*logp-advantage)).sum(1).mean()
        if self.objective=="Ranked":
            return -(advantage.softmax(1)*logp).sum(1).mean()
        # Adjust for over-confident choices by penalizing downside relative
        # to default as well as rewarding expected gains. The policy and the
        # observer both see the identical common measurements.
        gain=(cost[:,:1]-cost)/scale
        downside=(-gain).relu()
        utility=(gain-.5*downside).clamp(-1.5,1.5)*50.
        delta=(utility-utility.mean(1,True))-(z-z.mean(1,True))
        return torch.nn.functional.smooth_l1_loss(delta,torch.zeros_like(delta),beta=.75)
