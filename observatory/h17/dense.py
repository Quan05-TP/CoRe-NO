"""Dense-supervision adaptations of common sparse-input controls."""
from ..h15 import readers,operator
from . import propagation
import torch
from torch import nn
import numpy as np

class Comparator(readers.Competitor):
    def __init__(self,kind,plan):
        super().__init__(kind,plan)
        coordinates=propagation.locations()
        indices=torch.arange(500).view(5,10,10)[-1,3:7,3:7].flatten()
        operator.register(self,dict(central=indices,
                    sites=(coordinates-torch.tensor([0.,5.,5.5]))/torch.tensor([3.5,5.,5.])))
        if kind in ("UNet","FNO"):self.out[-1]=nn.Conv2d(24,5,1)
        elif kind=="DeepONet":self.trunk=operator.mlp(3,96,64)
        elif kind=="SHRED":self.body.decoder=operator.mlp(96,192,500)
        elif kind=="MLP":self.body[-1]=nn.Linear(128,500)
        else:raise KeyError(kind)

    def field(self,x):
        if self.arm in ("MLP","SHRED"):return self.body(x)
        if self.arm=="DeepONet":return self.branch(x)@self.trunk(self.sites).T
        z=x.new_zeros(len(x),self.times*400).scatter(1,self.ids.expand(len(x),-1),x)
        mat=torch.cat((z.view(len(x),-1,20,20),self.support.expand(len(x),-1,-1,-1)),1)
        return self.out(self.body(mat))[:,:,5:15,5:15].reshape(len(x),500)

    def forward(self,x):return self.field(x)[:,self.central]

    def loss(self,z,y,count):
        field=self.field(z)
        risk=operator.objective(field[:,self.central],y[:,:16])
        if not count:return risk
        target=y[-count:,16:].reshape(count,5,100)
        p=field[-count:].reshape(count,5,100)
        gap=operator.objective(p,target)
        rate=operator.objective(p[:,2:]-p[:,1:-1],target[:,2:]-target[:,1:-1])
        return risk+.24*gap+.06*rate
