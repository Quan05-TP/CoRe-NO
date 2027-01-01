"""Positive matrix polynomial for the coupled optical inverse. Validation only."""
import torch
from . import pair428 as ref

def polynomial(G,rhs,reg,order):
    # Jacobi scaling makes uncoupled cases exact. Nonnegative G gives a row upper bound.
    diag=G.diagonal(dim1=-2,dim2=-1)
    ridge=reg[...,0].expand_as(diag)
    s=(diag+ridge).rsqrt()
    I=torch.eye(G.shape[-1],device=G.device)
    M=G*s.unsqueeze(-1)*s.unsqueeze(-2)+I*(ridge*s.square()).unsqueeze(-1)
    L=M.sum(-1).amax(-1,keepdim=True).clamp_min(1.).unsqueeze(-1)
    # Newton doubling, storing the action-independent inverse approximation.
    X=I/L
    Y=I-M/L
    for j in range(order):
        X=X+X@Y
        if j+1<order:Y=Y@Y
    Q=X*s.unsqueeze(-1)*s.unsqueeze(-2)
    return Q@rhs,(1.-ridge*Q.diagonal(dim1=-2,dim2=-1)).clamp(0.,1.)

def centered(G,rhs,reg,order):
    # Twice-centered Schulz iterations with a graph-Laplacian diagonal bound.
    diag=G.diagonal(dim1=-2,dim2=-1)
    off=(G.sum(-1)-diag).clamp_min(0.)
    ridge=reg[...,0].expand_as(diag)
    p=diag+1.0001*off+ridge
    s=p.rsqrt()
    a=(ridge/p).amin(-1,keepdim=True)
    c=((diag-off+ridge)/p).amin(-1,keepdim=True)
    a=torch.maximum(a,c).clamp_max(1.).unsqueeze(-1)
    I=torch.eye(G.shape[-1],device=G.device)
    M=G*s.unsqueeze(-1)*s.unsqueeze(-2)+I*(ridge/p).unsqueeze(-1)
    for j in range(order):
        t=2./(1.+a)
        if j==0:X=t*(2*I-t*M)
        else:
            U=t*X
            X=U@(2*I-M@U)
            X=.5*(X+X.transpose(-2,-1))
        a=a*t.square()
    Q=X*s.unsqueeze(-1)*s.unsqueeze(-2)
    return Q@rhs,(1.-ridge*Q.diagonal(dim1=-2,dim2=-1)).clamp(0.,1.)

class Fast(ref.Model):
    def __init__(self,key):
        super().__init__("refine")
        self.kind=key
        self.order=int(key[-1])
        self.capture=False
        self.records=[]
    def compute(self,G,rhs,reg):
        method=centered if self.kind.startswith('cs')else polynomial
        z,r=method(G,rhs,reg,self.order)
        if self.capture:
            with torch.no_grad():
                n=G.shape[-1]
                eye=torch.eye(n,device=G.device)
                M=G+reg*eye
                Q=torch.linalg.inv(M.double())
                exact=Q@rhs.double()
                diag=1.-Q.diagonal(dim1=-2,dim2=-1)*reg[...,0]
                rel=(z-exact).norm()/exact.norm().clamp_min(.000001)
                defect=(M@z-rhs).norm()/rhs.norm().clamp_min(.000001)
                self.records.append([float(rel),float((r-diag).abs().mean()),float(defect)])
        return z,r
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
        with torch.autocast("cuda",enabled=False):
            di=(A.square()*gain).sum(-1)
            dz=(A*gain)@value.float()
            mass=di/(di+t[...,0])
            gram=(A*gain)@A.transpose(-1,-2)
            solved,explained=self.compute(gram,dz,t)
        stat=torch.cat((di.log1p(),mass,explained,mass-explained),1).transpose(1,2)
        sketch=local.transpose(1,2).flatten(2)
        prior=self.mixconv(torch.cat([sketch,stat],-1).transpose(1,2).reshape(b,128,self.n,self.n)).float().flatten(2)
        with torch.autocast("cuda",enabled=False):
            alpha=t*torch.exp(-2.5*prior.tanh()[...,None])
            feat,_=self.compute(gram,dz,alpha)
        code=self.proj(feat.transpose(1,2).flatten(2))+self.mix(sketch)
        code=code+self.aux(stat)
        code=code+self.output2(solved.transpose(1,2).flatten(2))
        self.geom=stat.detach()
        # An independent calibrated head sees the prediction features and measured sensitivity.
        # No backpropagation from risk to the field path. Clip the two parameter groups independently.
        desc=torch.cat([code.detach(),stat.detach(),prior.detach().transpose(1,2)],-1)
        self.risks=self.risk(desc.transpose(1,2).reshape(b,136,self.n,self.n)).float().clamp(-6.,4.)
        return code
