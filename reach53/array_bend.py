"""Decision learning by separating first-order agreement and convex remainder."""
import torch
from torch import nn
from torch.nn import functional as F
from .operator import dense
from .array_plan import K,GAPS,public,pay
from .array_reader import Chart,mixed,scale,DECIDE


def gain_components(truth,base,after):
    """Per-window agreement, remainder, movement and realized gain.

    Zero is a valid subgradient at zero residual. The arithmetic is done
    on the source side only. Each alternative uses the same residual.
    """
    e=(truth-base)[:,None,:]
    d=after-base[:,None,:]
    def inner(x,y):
        norm=torch.linalg.vector_norm(x,dim=-1,keepdim=True)
        u=torch.where(norm>0,x/norm.clamp_min(1.e-30),torch.zeros_like(x))
        return (u*y).sum(-1)*.25
    def center(x):return x-x.mean(-1,True)
    linear=.8*inner(center(e),center(d))+.2*inner(e,d)
    new=mixed(e-d)
    delta=mixed(e)-new
    remainder=linear-delta
    movement=mixed(d)
    return linear,remainder,movement,delta


@torch.no_grad()
def outcomes(reader,pool,cap=320):
    rows=[]
    for b in pool.split(cap):
        x=public(b)
        approx=reader(x)
        all_y=torch.stack([reader(pay(b,torch.full((len(b),),j,dtype=torch.long,device=x.device)))
                           for j in range(K)],1)
        y=b[:,-16:]
        a,r,m,g=gain_components(y,approx,all_y)
        norm=scale(x).unsqueeze(1)
        rows.append(torch.cat((x,torch.cat((a,r,m,g),1)/norm),1))
    t=torch.cat(rows)
    assert torch.isfinite(t).all()
    return t


def center(q):
    return q-q.mean(1,True)


class Switch(nn.Module):
    """Identical inputs. Expected movement alone is deliberately a proxy."""
    def __init__(self,kind,d=176):
        super().__init__()
        assert kind in DECIDE
        self.k=kind
        self.chart=Chart()
        self.proj=nn.Linear(180,d,bias=False)
        self.edge=nn.Linear(45,d,bias=False)
        self.head=dense(2*d+3,d,d)
        self.blend=dense(2*d,d,d)
        self.merge=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,3*K))
        self.rate=nn.Linear(d,3*K)
        # Canonical direction for each local frame under the four rotations.
        # Four extra actions target x<0, y<0, x>0 and y>0 respectively.
        from .frames import frames
        u=torch.as_tensor(frames(),dtype=torch.long)
        west=torch.tensor([[-1,0],[0,-1],[1,0],[0,1]])
        side=west[None]@u
        ids=(side@west.T).argmax(2)
        perms=torch.cat([torch.arange(K-4).expand(8,-1),ids.argsort(1)+K-4],1)
        self.register_buffer("perms",perms,persistent=False)

    def heads(self,x):
        assert x.shape[1]==50
        v,t,*_=self.chart.shared(x)
        if self.k=="NoSignal":
            v=v*0.
            t=torch.cat([t[:,:,:2],t[:,:,2:]*0.],-1)
        a=self.proj(v)
        b=self.edge(v.reshape(len(x),8,5,4,9)[:,:,:,0].flatten(2))
        h=self.head(torch.cat((a.square().log1p(),(a*b).asinh(),t),2))
        if self.k=="Plain":
            # Ordered global features alone, with no chart pooling.
            z=h[:,:1]
            z=z+self.blend(torch.cat([z,z],2))
            return self.merge(torch.cat([z[:,0],z[:,0]],1)).reshape(len(x),3,K)
        z=h+self.blend(torch.cat((h,h.mean(1,True).expand_as(h)),2))
        raw=self.merge(torch.cat([z,z.mean(1,True).expand_as(z)],2)).reshape(len(x),8,3,K)
        order=self.perms[None,:,None,:].expand(len(x),-1,3,-1)
        local=raw.gather(3,order)
        # Action sets have a final asymmetric station. Retain the identity
        # frame as a residual. No assumption of exact equivariance.
        return local.mean(1)+.25*self.rate(z[:,0]).reshape(len(x),3,K)

    def forward(self,x):
        raw=self.heads(x)
        a,b,d=raw.unbind(1)
        if self.k in ("Gain","Movement","Win","Plain","NoSignal"):return d
        if self.k=="Balance":return .5*(a-b+d)
        if self.k=="Adjust":return a-F.softplus(b)
        return a-b


def objective(net,batch,weight):
    x=batch[:,:50]
    a,r,m,y=batch[:,50:].chunk(4,1)
    u,v,z=net.heads(x).unbind(1)
    def regression(y,q):
        return F.mse_loss(center(q),12.*center(y))
    if net.k=="Win":return F.cross_entropy(z,y.argmax(1))
    if net.k=="Movement":return regression(m,z)
    if net.k in ("NoSignal","Plain","Gain"):return regression(y,z)
    second=F.softplus(v)if net.k=="Adjust"else v
    direction=regression(a,u)
    curve=regression(r,second)
    advantage=regression(y,u-second)
    direct=regression(y,z)
    if net.k=="Adjust":
        curve=F.mse_loss(r*12.,second)
    if net.k=="Balance":return .4*direct+.2*(direction+curve+advantage)
    return .25*(direction+curve)+.5*advantage


def fixed(calibration):
    g=calibration[:,48].long()
    denom=scale(calibration)
    gains=calibration[:,-K:]*denom[:,None]
    return torch.stack([gains[g==i].double().mean(0).argmax()for i in range(len(GAPS))])


def select(nets,x,defaults):
    # Always make a decision with public features only.
    assert x.shape[1]==50
    out={"Fixed":defaults[x[:,48].long()]}
    for key,net in nets.items():
        s=net(x)
        if not torch.isfinite(s).all():raise ArithmeticError(key)
        out[key]=s.argmax(1)
    return out
