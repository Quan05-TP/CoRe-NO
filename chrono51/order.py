"""Ordered and exchangeable components of reconstruction from three frames."""
import sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from interval46 import baseline as B
from orbit48 import response as H
from . import runner as U

BASE="2dda735c68f0efb877e6d011b5d2683c35eda5aa6dd60078ba254fc2268d1bfc"
PRIMARY="Chrono"
NAMES=(PRIMARY,"NoOrder","NoPotential","NoPath","NoGate","OrderOnly","JointGate","DirectPath")
REFIT=()
REPLAYS=("Potential","Memory","OpenPath","Guarded")
WIDTH=160


class Chrono(H.Reader):
    """Probability that each of three samples is the chronological middle."""
    def __init__(self,p,k):
        super().__init__(p,"GroupDeep")
        assert k in NAMES
        self.kind=k
        del self.trunk,self.body
        d=WIDTH
        self.frame=nn.Linear(64,d,bias=False)
        self.mix=B.block(2*d+8,192,d)
        self.spatial=nn.Linear(d,16,bias=False)
        self.bridge=B.block(3*d,160,1)
        self.path=B.block(168,320,3*64)
        self.output=B.block(2,96,64)
        self.price=B.block(2*d+12,128,12)

    def symmetry(self,x):
        # Both the displacement reference and the units for the potential
        # are symmetric in time. The chronological branch can use B.normalize.
        x=x.reshape(-1,3,25)
        a=x-x.mean((1,2),keepdim=True)
        size=a.square().mean((1,2),keepdim=True).clamp_min(1.e-30).sqrt()
        b=a/size
        t=b-b.mean(1,True)
        w=(3.*t.square().mean((1,2),keepdim=True)+.000004).sqrt()
        z=torch.cat((b,t/w),1)
        v=z.index_select(2,self.index).view(len(x),6,8,24).transpose(1,2)
        bits=self.mask[None].expand(len(x),-1,-1)
        extra=bits[:,:,None,:]*z[:,None,:,24:]
        v=torch.cat((v,extra),3)
        h=self.frame(torch.cat([v[:,:,:3],v[:,:,3:]],-1))
        common=h.mean(2,True)
        # Content of a frame relative to the unordered set. An even feature
        # cannot give a different order simply by flipping the field sign.
        even=torch.cat((h.square().log1p(),(h*common).asinh(),
                        bits[:,:,None,:].expand(-1,-1,3,-1)),3)
        context=self.mix(even)
        u=h*(1.+context.tanh())
        field=self.spatial(u)
        g=self.average(field[:,:,None])[:,0]
        # Score every possible middle without selecting an arrow of time.
        dif=u-u.mean(2,True)
        energy=dif.square()
        feature=torch.cat((context,energy.log1p(),(3.*energy-energy.sum(2,True)).asinh()),3)
        logits=self.bridge(feature.mean(1)).squeeze(-1)
        prob=logits.softmax(-1)
        # Squared deviation from a uniform posterior, range [0,1].
        signal=1.5*(prob-1./3.).square().sum(1,True)
        c=context.mean(1)
        summary=torch.cat((c.mean(1),c[:,1]),1)
        return g,size*w,logits,signal,summary

    def paths(self,x):
        b,s=B.normalize(x)
        g,w,logits,level,h=self.symmetry(x)
        potential=torch.stack([g[:,2]-g[:,1],-g[:,2],g[:,0]*0.],1)
        # Change coordinates for adding the spatial estimate to the path.
        potential=potential*w/s
        v,bits=self.pack(b)
        z=torch.cat([torch.cat([v,bits],2),torch.cat([-v,bits],2)])
        pos,neg=self.path(z).chunk(2)
        ray=(pos-neg).reshape(len(x),8,3,64)@self.output(self.center).T*.0625
        path=self.average(ray[:,:,None])[:,0]
        if self.kind in ("NoPotential","DirectPath"):potential=potential*0.
        if self.kind=="NoPath":path=path*0.
        # The order test sees gradients from the time index alone through
        # this gate. The upstream spatial representation is shared.
        gate=level if self.kind in ("JointGate","NoOrder")else level.detach()
        if self.kind in ("NoGate","DirectPath"):gate=gate*0.+1.
        if self.kind=="OrderOnly":gate=3.*logits.softmax(-1)[:,1:2].detach()
        memory=path*gate[:,:,None]
        return potential,memory,path,s,h,logits,level

    def dispatch(self,x):
        a,b,raw,s,h,q,level=self.paths(x)
        y=a+b
        aux=torch.cat([v.mean(-1).asinh()for v in (a.square(),b.square(),a*b)]+
                      [q.softmax(-1)],1)
        u=self.price(torch.cat((h,aux),1).detach()).reshape(len(x),3,4)
        odds,merit,risk,align=u.unbind(-1)
        risk=F.softplus(risk)
        if self.mode=="Potential":y=a
        if self.mode=="Memory":y=b
        if self.mode=="OpenPath":y=a+raw
        if self.mode=="Guarded":y=y*(merit>.25*risk)[:,:,None]
        return y,s,odds,merit,risk,align.tanh(),q,level

    def estimate(self,x):return self.dispatch(x)[:2]

    def loss(self,v,_):
        z,s,o,r,b,d,q,level=self.dispatch(v[:,:75])
        y=v[:,75:].view(-1,3,16)/s
        def size(t):return (t.square().mean(-1)+1.e-5).sqrt()
        e,h=size(z-y),size(y)
        skill=(h-e.detach())/(h+e.detach())
        align=(z.detach()*y).mean(2)/(size(z.detach())*h)
        aux=F.binary_cross_entropy_with_logits(o,(e.detach()<h).float())
        aux=aux+F.smooth_l1_loss(r,skill)+F.smooth_l1_loss(b,F.relu(-skill))+F.mse_loss(d,align)
        # Symmetric scorer with all three candidate middles. This loss
        # equals the loss averaged over all six shuffled presentations.
        order=-q.log_softmax(1)[:,1].mean()
        if self.kind in ("NoOrder","DirectPath","NoPath"):order=order*0.
        return e.mean()+.045*aux+.04*order


def factory(p,k):return Chrono(p,k)


def launch(home,code,slot):
    import fcntl
    U.pinned(home,code)
    print("pending",slot,code,time.time(),flush=True)
    with (home/f"base51{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=U.R.read(U.V.root(home,BASE)/f"complete{slot}.json")
        assert p["slot"]==slot and p["code"]==BASE
        U.run(home,code,slot,NAMES+REFIT,factory,BASE)


if __name__=="__main__":launch(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
