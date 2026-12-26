"""Independent response innovations after a prefix encoder has been frozen."""
from contextlib import contextmanager
import torch
from torch import nn
import torch.nn.functional as F
from . import pilot as J,response as R,laboratory as L,waves as W


SEED=433807


@contextmanager
def fresh():
    before=L.SEEDS
    assert abs(SEED-before[0])>500
    L.SEEDS=(SEED,*before[1:])
    try:yield
    finally:L.SEEDS=before


def load(base):
    with fresh():
        return W.load(base/"feedback",0)[0]


class Adjust(nn.Module):
    def __init__(self,encoder,width=96,rank=24,kind="Adjust"):
        super().__init__()
        self.encoder=encoder.requires_grad_(False)
        self.kind=kind
        self.width=width
        self.rank=rank
        w=encoder.width
        self.profile=nn.Sequential(nn.Linear(w,width),nn.SiLU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.candidates=nn.Linear(width,288*rank)
        self.response=nn.Linear(width,16*rank)
        self.base=nn.Linear(width,288)
        self.correction=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,288))
        self.register_buffer("unit",torch.tensor(rank**-.5))

    @property
    def enc(self):
        return self.encoder.enc

    def forward(self,x):
        with torch.no_grad():
            prior=self.encoder(x)
        h=self.profile(prior.ctx)
        u=self.candidates(h).unflatten(-1,(288,self.rank))*self.unit
        y=self.response(h).unflatten(-1,(16,self.rank))*self.unit
        d=.08+F.softplus(self.base(h)-.2)
        return R.State(prior.mean,torch.cat([u,y],1),d,h,prior.amp,prior.ref,prior.scale)

    def reward(self,q,mean,var,beta,amount):
        pred=self.correction(q.ctx.detach())
        return amount.detach()+.015*pred

    def loss(self,all_x,ids):
        q=self(all_x[:,:67])
        t=(all_x[:,67:355]-q.ref)/q.scale
        label=all_x[:,355:]/q.amp
        obs=all_x[:,67:355].gather(1,ids.clamp_min(0))
        m,v,beta,amount=R.marginal(q,ids,obs)
        dx=t-m[:,:288]
        err=m[:,288:]-label
        before=(err.square().mean(1,keepdim=True)+.01**2).sqrt()
        post=err[:,None]+beta*dx.unsqueeze(-1)
        after=(post.square().mean(-1)+.01**2).sqrt()
        # Learn the effect within each window, not the level of prefix error.
        scale=.2+(q.mean[:,288:]-label).square().mean(1,keepdim=True).sqrt().detach()
        change=(after-before.detach())/scale
        # Never backpropagate a reward for first making the prediction worse.
        actual=(after-before)/scale
        # Encourage reliable conditional exterior means. Correlated sites
        # should yield a small conditional innovation on actual new data.
        ext=(v.log()+dx.square().clamp_max(25.)/v).mean()
        mask=torch.zeros_like(amount).scatter_add_(1,ids.clamp_min(0),(ids>=0).to(v))
        top=(amount.detach().clamp_max(.2)*75.-100.*mask).softmax(1)
        target=(.70*change.mean()+.30*(top*change).sum(1).mean())
        pred=self.reward(q,m,v,beta,amount)
        gain_loss=F.smooth_l1_loss(pred,(-actual).detach().clamp(-.15,.15),beta=.02)
        return 25.*target+.05*ext+2.*(before/scale).mean()+2.*gain_loss


def run(base,name,seed=43431,steps=2048,batch=160,device="cuda",lr=.001,**kw):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    net=R.Effect()
    net.load_state_dict(torch.load(base/"pilotA.pt",map_location="cpu",weights_only=True))
    model=Adjust(net,**kw).to(device)
    t=torch.as_tensor(load(base),device=device)
    x,m=W.load(base/"physics",1)
    def screen(a,k):
        modes=("Effect","Cov","Original") if k<steps else ("Effect","Cov","Original","Volume","Open","Inner","Spread","Uniform")
        J.evaluate(a,x,m,modes)
    return J.fit(model,t,steps=steps,batch=batch,lr=lr,every=512,callback=screen,save=base/(name+".pt"))
