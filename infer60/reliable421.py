"""Joint information, lightweight direct and matched mask-aware baselines for FD-DOT."""
import math,torch
from torch import nn
from torch.nn import functional as F
from . import map414 as base
from .map414 import encode,average,mlp,query,Block,Pool
from .novel416 import Model as Parent
METHODS=("attention","diagonal","physical","inverse","gram","double","refine","norm")
class Model(Parent):
    def __init__(self,key,n=10):
        super().__init__("direct",n)
        self.key=key
        self.output2=nn.Linear(96,96)
        self.mixconv=nn.Sequential(nn.Conv2d(96+32,64,1),Block(64),nn.Conv2d(64,8,1))
        self.risk=nn.Sequential(nn.Conv2d(96+32+8,64,1),Block(64),nn.Conv2d(64,2,1))
        self.risks=None
        self.geom=None
    def spatial(self,h,p,m,glob):
        b,s,d=h.shape
        n=self.n**2
        geom=self.geometry(p)
        inc,width=self.relative(geom).float().chunk(2,-1)
        temperature,length,reg=self.context(glob).float().chunk(3,-1)
        bias,reliability=self.scale(h).float().chunk(2,-1)
        factor=h.new_tensor([2.,5.,10.,16.,22.,36.,50.,82.]).float()
        r=geom[...,6:7]*factor
        q=(inc+.35*width.tanh()*r-r*torch.exp(.5*length[:,None,None].tanh()))
        k=q.permute(0,3,2,1)*torch.exp(.25*temperature[:,:,None,None].tanh())
        valid=m[:,None,None,:]
        value=self.values(h).view(b,s,8,12).permute(0,2,1,3).float()
        att=torch.softmax((k+bias.transpose(1,2)[:,:,None]).masked_fill(~valid,-1e7),-1)
        local=att@value
        A=k.clamp(-25.,4.).exp()*valid
        A=A/(A.sum(2,keepdim=True)+.03)
        gain=.20+1.60*torch.sigmoid(reliability.transpose(1,2)[:,:,None])
        t=(.001+torch.exp(-3.+2.5*torch.tanh(reg)))[:,:,None,None]
        eye=torch.eye(n,device=h.device)
        with torch.autocast("cuda",enabled=False):
            gram=(A*gain)@A.transpose(-1,-2)
            di=gram.diagonal(dim1=2,dim2=3).clamp_min(0.)
            dz=(A*gain)@value.float()
            crude=dz/(di[...,None]+t)
            mass=di/(di+t[...,0])
            mat=gram+eye*t
            diagOnly=self.key in ("attention","diagonal","physical")
            if diagOnly:
                solved=crude
                explained=mass
            else:
                post=torch.linalg.solve_ex(mat,torch.cat([dz,eye.expand(b,8,n,n)],3))[0]
                solved=post[...,:12]
                explained=(1.-t[...,0]*post[...,12:].diagonal(dim1=2,dim2=3)).clamp(0,1)
        stat=torch.cat((di.log1p(),mass,explained,mass-explained),1).transpose(1,2)
        sketch=local.transpose(1,2).flatten(2)
        prior=self.mixconv(torch.cat([sketch,stat],-1).transpose(1,2).reshape(b,128,self.n,self.n)).float().flatten(2)
        if self.key=="attention":
            feat=local
        elif self.key=="diagonal":feat=crude
        elif self.key in ("physical","refine","double"):
            with torch.autocast("cuda",enabled=False):
                alpha=t*torch.exp(-2.5*prior.tanh()[...,None])
                if self.key=="physical":feat=dz/(di[...,None]+alpha)
                else:feat=torch.linalg.solve_ex(gram+eye*alpha,dz)[0]
        elif self.key=="norm":feat=solved/explained.clamp(.03)[:,:,:,None].sqrt()
        else:feat=solved
        code=self.proj(feat.transpose(1,2).flatten(2))+self.mix(sketch)
        if self.key!="inverse":code=code+self.aux(stat)
        if self.key=="refine":code=code+self.output2(solved.transpose(1,2).flatten(2))
        self.geom=stat.detach()
        # An independent calibrated head sees the prediction features and measured sensitivity.
        # Detaching means no change to the primary objective or the inferred field from this loss.
        desc=torch.cat([code.detach(),stat.detach(),prior.detach().transpose(1,2)],-1)
        self.risks=self.risk(desc.transpose(1,2).reshape(b,136,self.n,self.n)).float().clamp(-6.,4.)
        return code
def risk_loss(model,e):
    target=F.adaptive_avg_pool2d(e.detach().square().mean(3).permute(0,3,1,2),10)
    logvar=model.risks
    return .5*(logvar+target*torch.exp(-logvar)).mean()
