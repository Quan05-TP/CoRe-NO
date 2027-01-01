"""Joint information, lightweight direct and matched mask-aware baselines for FD-DOT."""
import math,torch
from torch import nn
from torch.nn import functional as F
from . import map414 as base
from .map414 import encode,average,mlp,query,Block,Pool
from .novel416 import Model as Parent
METHODS=("refine","local2","inverse","gram","physical","attention","splat","global")
PRIMARY="refine"
class Model(Parent):
    def __init__(self,key,n=10):
        super().__init__("direct",n)
        self.key=key
        if key=="global":
            self.pool=Pool(96,4)
            self.compress=mlp(109,192,6*6*96)
        self.output2=nn.Linear(96,96)
        self.mixconv=nn.Sequential(nn.Conv2d(96+32,64,1),Block(64),nn.Conv2d(64,8,1))
        self.risk=nn.Sequential(nn.Conv2d(96+32+8,64,1),Block(64),nn.Conv2d(64,2,1))
        self.risks=None
        self.geom=None
    def forward(self,x,p,m):
        # All eight estimators use the very same 10 x 10 decoder, including global.
        a,c=encode(x,p,m)
        h=self.pool(a,p,m)
        glob=torch.cat((average(h,m),c),1)
        f=self.spatial(h,p,m,glob).reshape(len(x),self.n,self.n,96)
        g=self.global_head(glob)[:,None,None].expand(-1,self.n,self.n,-1)
        z=self.volume(torch.cat((f,g),-1).permute(0,3,1,2))
        return self.base(glob).float()[:,None,None,None]+z.float()
    def spatial(self,h,p,m,glob):
        b,s,d=h.shape
        if self.key=="global":
            u=self.compress(glob).view(b,6,6,96).permute(0,3,1,2)
            code=F.interpolate(u,size=10,mode="bilinear",align_corners=False).flatten(2).transpose(1,2)
            di=glob.new_zeros(b,100,32)
            prior=glob.new_zeros(b,100,8)
            self.geom=di
            inp=torch.cat([code.detach(),di,prior],-1)
            self.risks=self.risk(inp.transpose(1,2).reshape(b,136,10,10)).float().clamp(-6.,4.)
            return code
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
            di=(A.square()*gain).sum(-1)
            dz=(A*gain)@value.float()
            crude=dz/(di[...,None]+t)
            mass=di/(di+t[...,0])
            solved=crude
            explained=mass
            if self.key in ("inverse","gram","refine"):
                gram=(A*gain)@A.transpose(-1,-2)
                mat=gram+eye*t
                if self.key=="inverse":
                    solved=torch.linalg.solve_ex(mat,dz)[0]
                else:
                    post=torch.linalg.solve_ex(mat,torch.cat([dz,eye.expand(b,8,n,n)],3))[0]
                    solved=post[...,:12]
                    explained=(1.-t[...,0]*post[...,12:].diagonal(dim1=2,dim2=3)).clamp(0,1)
        stat=torch.cat((di.log1p(),mass,explained,mass-explained),1).transpose(1,2)
        sketch=local.transpose(1,2).flatten(2)
        prior=self.mixconv(torch.cat([sketch,stat],-1).transpose(1,2).reshape(b,128,self.n,self.n)).float().flatten(2)
        if self.key=="attention":
            feat=local
        elif self.key=="splat":
            feat=dz/((A*gain).sum(-1,keepdim=True)+.02)
        elif self.key in ("physical","refine","local2"):
            with torch.autocast("cuda",enabled=False):
                alpha=t*torch.exp(-2.5*prior.tanh()[...,None])
                if self.key in ("physical","local2"):feat=dz/(di[...,None]+alpha)
                else:feat=torch.linalg.solve_ex(gram+eye*alpha,dz)[0]
        else:feat=solved
        code=self.proj(feat.transpose(1,2).flatten(2))+self.mix(sketch)
        if self.key!="inverse":code=code+self.aux(stat)
        if self.key in ("refine","local2"):code=code+self.output2(solved.transpose(1,2).flatten(2))
        self.geom=stat.detach()
        # An independent calibrated head sees the prediction features and measured sensitivity.
        # No backpropagation from risk to the field path. Clip the two parameter groups independently.
        desc=torch.cat([code.detach(),stat.detach(),prior.detach().transpose(1,2)],-1)
        self.risks=self.risk(desc.transpose(1,2).reshape(b,136,self.n,self.n)).float().clamp(-6.,4.)
        return code
def risk_loss(model,e):
    target=F.adaptive_avg_pool2d(e.detach().square().mean(3).permute(0,3,1,2),10)
    logvar=model.risks
    return .5*(logvar+target*torch.exp(-logvar)).mean()
