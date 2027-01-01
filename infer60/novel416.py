"""Spatially coupled response, ablations and mask-conditional local uncertainty."""
import math,torch
from torch import nn
from torch.nn import functional as F
from .map414 import Model as Base,encode,average,mlp,Vol,Pool,query,Block
METHODS=("attend","residual","unscaled","direct","recover","gate","resolution","screen")
class Model(Base):
    def __init__(self,key,n=10):
        super().__init__("hybrid",n)
        self.key=key
        # Forward kernels depend on relative probe geometry, global state and token reliability.
        self.relative=mlp(10,48,16)
        self.context=mlp(109,64,24)
        self.scale=mlp(96,64,16)
        self.aux=mlp(32,48,96)
        self.smooth=mlp(96+32,64,8)
    def spatial(self,h,p,m,glob):
        b,s,d=h.shape
        n=self.n**2
        geom=self.geometry(p)
        inc,width=self.relative(geom).float().chunk(2,-1)
        temperature,length,reg=self.context(glob).float().chunk(3,-1)
        bias,reliability=self.scale(h).float().chunk(2,-1)
        factor=h.new_tensor([2.,5.,10.,16.,22.,36.,50.,82.]).float()
        # Learned directional curvature and fall-off can change by scan.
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
        if self.key=="unscaled":gain=torch.ones_like(gain)
        # Eliminate the common unknown measurement offsets before reconstruction.
        center=self.key not in ("unscaled","direct")
        norm=(gain*valid).sum(-1,keepdim=True).clamp_min(.01)
        if center:
            A=(A-(gain*A).sum(-1,keepdim=True)/norm)*valid
            with torch.autocast("cuda",enabled=False):value=value.float()-((gain*valid)@value.float())/norm
        t=(.001+torch.exp(-3.+2.5*torch.tanh(reg)))[:,:,None,None]
        eye=torch.eye(n,device=h.device)
        with torch.autocast("cuda",enabled=False):
            gram=(A*gain)@A.transpose(-1,-2)
            di=gram.diagonal(dim1=2,dim2=3).clamp_min(0.)
            dz=(A*gain)@value.float()
            den=di[...,None]+t
            crude=dz/den
            mat=gram+eye*t
            post=torch.linalg.solve_ex(mat,torch.cat([dz,eye.expand(b,8,n,n)],3))[0]
            solved=post[...,:12]
            explained=(1.-t[...,0]*post[...,12:].diagonal(dim1=2,dim2=3)).clamp(0,1)
        diag=di/(di+t[...,0])
        stat=torch.cat((di.log1p(),diag,explained,diag-explained),1).transpose(1,2)
        sketch=local.transpose(1,2).flatten(2)
        local_code=self.mix(sketch)
        shrink=self.smooth(torch.cat((sketch,stat),-1)).float().sigmoid().transpose(1,2)[...,None]
        if self.key=="attend":
            feat=local
        elif self.key=="residual":
            feat=crude
        elif self.key=="gate":
            feat=shrink*solved+(1.-shrink)*crude
        elif self.key=="screen":
            # Second common adjoint through a learned spatial diagonal prior.
            with torch.autocast("cuda",enabled=False):
                adj=gram+eye*(t/(.05+shrink))
                feat=torch.linalg.solve_ex(adj,dz)[0]
        else:feat=solved
        code=self.proj(feat.transpose(1,2).flatten(2))
        if self.key in ("gate","resolution","screen","residual","attend"):
            if self.key in ("residual","attend"):
                stat=torch.cat((di.log1p(),diag,diag,diag.square()),1).transpose(1,2)
            code=code+self.aux(stat)
        return local_code+code
