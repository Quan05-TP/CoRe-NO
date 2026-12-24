"""Production family for the observation-conditioned strip estimate.

The family is selected before accessing either reserve. The two clocks
in the measurement model are distinct from the two training budgets.
"""
import torch
from torch import nn
from . import oriented as A, coincident as J
Z,C,O,M=A.Z,A.C,A.O,A.M


class Observer(A.Predictor):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,None)
        if name=="Local":
            self.synchronous=A.L.Present(mode,"PairRate",data)
        else:
            self.synchronous=J.Local(mode,name,data)
        self.coeff=.43
        if name in ("Shallow","Thin","Low"):
            self.coeff=.25
        if name=="Max":
            self.coeff=.68

    @torch.no_grad()
    def structure(self,x,q):
        # Store only public rows for later independent replication of
        # paired predictive likelihoods, never as inputs to a forecast.
        _,_,_,w,l,g=q.split((9,160,640,384,160,1),1)
        a=self.bridge(x)
        v=x.index_select(1,self.stencil[:2].flatten()).view(len(x),2,-1)
        rate=40.*(v[:,0]-v[:,1]).square().mean(-1,keepdim=True).sqrt()
        return torch.cat([w,l,g,a*g+(1.-a)*rate,a],1)

    def bridge(self,x):
        t=super().bridge(x)
        if self.name in ("Soft","SoftThin","SoftWide","SoftHigh","SoftLite"):
            q=A.K.statistic(x,self)[0]
            c=.368 if self.lag==2 else .39
            q=(q/c**6).clamp_max(1.)
            return q*q*(3.-2.*q)
        return t


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Observer(name,mode,w,d,data),A.objective
