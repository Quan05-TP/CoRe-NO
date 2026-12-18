"""Give each residual network the same analytic starting point as Phase."""
from pathlib import Path
import sys
import torch
from torch import nn

from evolve import dispersion,net,panel
from . import worker


class Residual(nn.Module):
    def __init__(self,arm,mask):
        super().__init__()
        self.body=net.build(arm,mask)
        m,p,d=dispersion._maps()
        for name,v in zip(("maps","prec","det"),(m,p,d)):
            self.register_buffer(name,torch.tensor(v,dtype=torch.float32))
        self.register_buffer("idx",torch.tensor(panel.MASK.flatten()).nonzero().flatten())
        self.gain=nn.Parameter(torch.zeros(1))

    def forward(self,x):
        z=x.flatten(2).index_select(2,self.idx).flatten(1)
        energy=((z@self.prec)*z[None]).sum(-1).T/74.
        weights=(-.175*(self.det+74*energy.clamp_min(1.e-10).log())).softmax(1)
        base=((z@self.maps)*weights.T[:,:,None]).sum(0)
        return base.view(len(z),2,100)+self.gain*self.body(x)


def build(arm,mask):
    if arm in worker.neural.ARMS:
        return worker.neural.build(arm,mask)
    return Residual(arm,mask)


def main(public,root,slot):
    worker.build=build
    worker.CAP=6.
    worker.work(public,root,slot,["time"],worker.ARMS)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
