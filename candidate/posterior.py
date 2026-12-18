"""Supplementary experiment. Learn posterior model probabilities from source data."""
import sys
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from evolve import panel, clockfit
from latent import base,common
from resolve import fair
from . import fit,physics,paired,ensemble

ARMS=("Posterior","UniformEvidence","RiskOnly","SameConvGRU","SameFNO","SameUNet")


class WeightModel(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        for key,v in zip(("maps","prec","det"),physics._maps(tuple(np.argwhere(panel.MASK).ravel()))):
            self.register_buffer(key,torch.tensor(v,dtype=torch.float64))
        self.register_buffer("idx",torch.tensor(np.flatnonzero(panel.MASK)))
        xy=np.argwhere(panel.MASK)
        obs=np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
        pairs, rev=np.unique((obs[:,None]-obs).reshape(-1,3),axis=0,return_inverse=True)
        probes=[]
        for v,noise in physics._laws(pairs.T.astype(float)):
            k=v[rev].reshape(75,75)+noise*np.eye(75)
            probes.append(physics.bank._condition(k[:45,:45],k[:45,45:])[0])
        self.register_buffer("probe",torch.tensor(np.stack(probes),dtype=torch.float64))
        if arm in common.CONTROLS:
            self.body=common.net.build(arm[4:],panel.MASK)
            self.gain=nn.Parameter(torch.zeros(()))
        else:
            self.adjust=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))
            nn.init.zeros_(self.adjust[-1].weight)
            nn.init.zeros_(self.adjust[-1].bias)

    def forward(self,x):
        z=x.flatten(2).index_select(2,self.idx).flatten(1).double()
        off=z.mean(1,keepdim=True)
        z=z-off
        e=(((z@self.prec)*z[None]).sum(2).T/74).clamp_min(1.e-15)
        ll=-.25*(self.det+74*e.log())
        initial=ll.softmax(1)
        raw=(z@self.maps).transpose(0,1).reshape(len(x),72,2,100)
        middle=raw.mean(2)
        change=raw[:,:,1]-raw[:,:,0]
        rapid=initial[:,:32].sum(1,keepdim=True)
        strat=initial[:,48:].sum(1,keepdim=True)
        scale=.84+.10*rapid-.15*strat
        speed=.70+.26*rapid+.23*strat
        mid=middle.mean(2,keepdim=True)
        middle=mid+(middle-mid)*scale[:,:,None]
        change=change*speed[:,:,None]
        if self.arm in common.CONTROLS:
            wm=wd=initial
        else:
            test=(z[:,:45]@self.probe).transpose(0,1).reshape(len(z),72,2,15)
            truth=z[:,None,45:].reshape(len(z),1,2,15)
            delta=test[:,:,1]-test[:,:,0]
            actual=truth[:,:,1]-truth[:,:,0]
            mse=lambda a:a.square().mean(-1)
            level=mse(z)[:,None]+1.e-7
            risk=(test-truth).square().mean((2,3))/level
            dr=mse(delta-actual)/(mse(actual)+.01)
            align=(delta*actual).mean(-1)/((mse(delta)+1.e-5)*(mse(actual)+1.e-5)).sqrt()
            mean=lambda a:(a*initial[:,:,None]).sum(1,keepdim=True)
            features=torch.stack([risk,dr,align,mse(test.mean(2)),mse(delta),
                (ll-ll.amax(1,keepdim=True)),initial,e.log(),mse(middle),mse(change),
                mse(middle-mean(middle)),mse(change-mean(change))],-1)
            if self.arm=="UniformEvidence":
                features=torch.cat((torch.zeros_like(features[:,:,:5]),features[:,:,5:]),2)
            if self.arm=="RiskOnly":
                features=torch.cat((features[:,:,:5],torch.zeros_like(features[:,:,5:])),2)
            a,b=self.adjust(features.float().asinh()).double().unbind(-1)
            wm=(ll+3.*a.tanh()).softmax(1)
            wd=(ll+3.*b.tanh()).softmax(1)
        center=(wm[:,:,None]*middle).sum(1)+off
        diff=(wd[:,:,None]*change).sum(1)
        pred=ensemble._join(center,diff).float()
        if self.arm in common.CONTROLS:
            return pred+self.gain*self.body(x)
        if self.training:
            return pred,middle+off[:,None],change,wm,wd
        return pred


def criterion(pred,y):
    if not isinstance(pred,tuple):
        return base.loss(pred,y)
    point,m,d,wm,wd=pred
    def logscore(v,actual,w):
        err=(v-actual[:,None]).square().mean(2)
        scale=err.mean(1,keepdim=True).clamp_min(.005)
        return -torch.logsumexp(w.clamp_min(1e-30).log()-4.*err/scale,1).mean()
    return base.loss(point,y)+.06*(logscore(m,y.mean(1),wm)+logscore(d,y[:,1]-y[:,0],wd))


def build(arm,mask):
    if arm not in ARMS or not np.array_equal(mask,panel.MASK):
        raise ValueError(arm)
    return WeightModel(arm)


if __name__=="__main__":
    loader=SimpleNamespace(source_data=paired.augment,joint=fair.joint,choose=fair.choose,
        common=fair.common,signed=fair.signed,__name__="posterior",__file__=__file__)
    with patch.multiple(fit,ARMS=ARMS,build=build,objective=criterion,fair=loader):
        fit.work(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
