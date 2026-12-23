"""Decide between layouts using paired, source-only interventions on readings.

Both branches of the numerical design fold are observable before deployment.
In the field only the common 16 values are ever passed to the selector.
Use the orbit of a pilot (reflections and temporal contrast)
and a stabilized *common* denominator for RMSE change. Keep track of the
raw-fit regression as a competing policy, rather than only an oracle.
"""
import torch
from torch import nn
from ..h15 import pilots
from ..h15.source import norm,rms

def index():
    # Go between the two entries on the lower and upper faces, then
    # between the two on the lateral edges. Only pilot points are used.
    p=torch.arange(8)
    horizontal=torch.tensor([1,0,3,2,6,7,4,5])
    vertical=torch.tensor([2,3,0,1,5,4,7,6])
    return torch.stack((p,horizontal,vertical,horizontal[vertical]))

class Pilot(nn.Module):
    def __init__(self,h=80):
        super().__init__()
        self.register_buffer("idx",index(),persistent=False)
        self.stem=nn.Sequential(nn.Linear(8*4+12,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(2*h,64),nn.SiLU(),nn.Linear(64,2))
    def features(self,x):
        # Do not use the absolute offset or units for solver recognition.
        z,s=norm(x)
        p,q=z[:,:8],z[:,8:]
        delta=p-q
        aa=p[:,4:6]-p[:,6:]
        signal=torch.stack((p,q,delta/(.03+rms(delta)),torch.abs(delta)),1)
        levels=torch.cat((rms(p),rms(delta),rms(delta[:,:4]),rms(delta[:,4:]),
                         rms(aa),rms(p[:,:2]-p[:,2:4])),1)
        rows=signal[:,:,self.idx].transpose(1,2).flatten(2)
        return torch.cat((rows,torch.cat((levels,.24*levels.log()),1)[:,None].expand(-1,4,-1)),2)

    def score(self,h):
        u=self.stem(h)
        return self.head(torch.cat([u.mean(1),u.amax(1)],1))
    def forward(self,x):
        if x.shape[-1]!=16:raise ValueError("pilot is not the current layout")
        return self.score(self.features(x))

def targets(pilot,y,predictions):
    # Exact RMSE difference, scaled by observed variation. Limit influence
    # of degenerate pilots with an observed-only trace increment.
    gain=rms(y) - rms(y[:,None,:]-predictions).squeeze(-1)
    weight=norm(pilot)[1]+rms(pilot[:,:8]-pilot[:,8:])+.000001
    return (gain/weight).clamp(-.70,.70)

def fit(x,y,predictions,seed,steps=2300,batch=640):
    if x.size(-1)!=16:raise ValueError("pilot columns")
    torch.manual_seed(seed)
    model=Pilot().to(x.device)
    feats=model.features(x)
    score=targets(x,y,predictions)
    # A common rate across solver subsets is possible through random
    # interleaving of an equal-sized source-balanced design partition.
    g=torch.Generator(device=x.device).manual_seed(seed+773)
    optim=torch.optim.AdamW(model.parameters(),lr=.00155,weight_decay=.02,fused=x.is_cuda)
    ids=torch.arange(batch,device=x.device)%len(x)
    def step():
        v=model.score(feats[ids])
        diff=v-score[ids]
        loss=diff.square().mean()+2.*(diff[:,0]-diff[:,1]).square().mean()
        loss.backward()
        return loss
    graph=None
    if x.is_cuda:
        for _ in range(4):
            optim.zero_grad(set_to_none=True)
            step()
        graph=torch.cuda.CUDAGraph()
        optim.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            loss=step()
    for draw in torch.randint(len(x),(steps,batch),device=x.device,generator=g).unbind():
        ids.copy_(draw)
        if graph is None:
            optim.zero_grad(set_to_none=True)
            loss=step()
        else:graph.replay()
        optim.step()
    if not torch.isfinite(loss):raise ValueError("pilot")
    return model.eval()
