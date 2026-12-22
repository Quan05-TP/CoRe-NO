"""Shared mixed-layout reader, neural controls and shift-aware verification score."""
import torch
from torch import nn
from chronos.neural import _geometry
from evolve import net
from observatory import inputs, modes
from . import operator_net

ARMS=("full","fixed","nocheck","shrink","H10","FNO","UNet","ConvGRU")


class Reader(nn.Module):
    def __init__(self,arm,layouts):
        super().__init__()
        self.arm=arm
        self.register_buffer("layouts",torch.as_tensor(layouts,dtype=torch.long))
        if arm in operator_net.ARMS:
            self.body=operator_net.Operator(arm)
        elif arm=="H10":
            self.body=modes.ModalOperator("full")
        else:
            geom=[_geometry(inputs.mask(xy)) for xy in layouts]
            self.register_buffer("lift",torch.stack([g[1] for g in geom]))
            self.register_buffer("static",torch.cat([g[2] for g in geom]))
            self.body={"UNet":net._UNet,"FNO":net._FNO,"ConvGRU":net._ConvGRU}[arm]()
            self.gain=nn.Parameter(torch.zeros(()))

    def forward(self,z,ids,prior):
        if self.arm in operator_net.ARMS:
            return self.body(z,self.layouts.index_select(0,ids),prior)
        if self.arm=="H10":
            return self.body(z,self.layouts.index_select(0,ids),prior)[0]
        fields=(z@self.lift.index_select(0,ids)).reshape(-1,5,20,20)
        raw=self.body(fields,self.static.index_select(0,ids))
        return prior+self.gain*raw[:,:,5:15,5:15].flatten(2)


def features(z,prior):
    # Distributional support uses common readings, independently for each example.
    v=z[:,1:]-z[:,:-1]
    d=v[:,1:]-v[:,:-1]
    def power(t):
        return (t.square().mean(-1)+1.e-6).sqrt()
    shape=power(z)
    level=power(prior)
    motion=power(prior[:,1:]-prior[:,:1])
    return torch.cat((shape,power(v),power(d),level,motion),-1).log()


def support(templates,ref,test):
    """Nearest-neighbour nonconformity. Cutoff calibrated on selection histories only."""
    scale=templates.std(0).clamp_min(.1)
    a=templates/scale
    def gap(q):
        return torch.cdist(q/scale,a).topk(5,largest=False).values.mean(-1)
    val=gap(ref)
    threshold=torch.sort(val).values[int(.9*len(ref))]
    query=gap(test)
    return query/threshold.clamp_min(1.e-6)


def guarded(x,prior,ratio):
    # Exact fallback outside the support of the source calibration scores.
    return torch.where((ratio<=1.)[:,None,None],x,prior)
