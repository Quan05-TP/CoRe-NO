"""Exploratory signed innovation after H3, evaluated separately on H4."""
import sys
from pathlib import Path
import torch
from . import common, fit


NAMES = ("Signed", "Positive", "NoAlignment")


class Signed(common.Observer):
    def __init__(self,arm):
        super().__init__("Observer")
        self.arm = arm

    def forward(self,x):
        z = x.flatten(2).index_select(2,self.idx).flatten(1).double()
        z = z-z.mean(1,keepdim=True)
        # A fixed posterior is available to every H4 neural method.
        with torch.no_grad():
            prior = self.fixed(x)
        path = (z@self.maps).transpose(0,1).reshape(len(z),-1,2,100)
        delta = path[:,:,1]-path[:,:,0]
        pred = (z[:,:45]@self.probe).transpose(0,1)
        observed = z[:,None,45:]
        trial = pred[:,:,15:]-pred[:,:,:15]
        truth = observed[:,:,15:]-observed[:,:,:15]
        prior_d = prior[:,1:]-prior[:,:1]
        rms = lambda v: (v.square().mean(2)+.0001).sqrt()
        similarity = lambda a,b: (a*b).mean(2)/(rms(a)*rms(b))
        error = (pred-observed).square().mean(2)
        energy = (((z@self.prec)*z[None]).sum(2).T/74).clamp_min(1.e-15)
        risk = (error+.02*z.square().mean(1,keepdim=True)+1.e-15).log()
        w = (-.19*(self.det+74*energy.log())-3*risk).softmax(1)
        align = float(self.arm!="NoAlignment")
        feats = [w,energy.log(),risk,rms(trial),rms(delta),
                 align*similarity(trial,truth),align*similarity(delta,prior_d),
                 align*similarity(trial,truth-trial),rms(trial-truth),
                 rms(path.mean(2)),rms(prior_d).expand_as(w),rms(truth).expand_as(w)]
        a,b,c = self.f(torch.stack(feats,2).float().asinh()).double().unbind(2)
        # Corrections have bounded total variation. Fast dynamics remain
        # anchored when calibration is transferred from slow source tasks.
        slow = (1.-((z[:,15:]-z[:,:60]).square().mean(1,keepdim=True)/
                     (z.square().mean(1,keepdim=True)+1.e-12)-.25)/.6).clamp(0.,1.)
        coef = (w+.02).log()+a.tanh()
        coeff = coef.softmax(1)*b.tanh()
        if self.arm=="Positive":
            coeff = coeff.clamp_min(0.)
        change = (coeff[:,:,None]*delta).sum(1)
        change = change*(.30*slow*rms(truth)/rms(change[:,None]).clamp_min(.12))
        center = (w[:,:,None]*c.tanh()[:,:,None]*(path.mean(2)-prior.mean(1,keepdim=True))).sum(1)
        out = .15*slow*center
        return prior.float()+torch.stack((out-.5*change,out+.5*change),1).float()

    def install(self):
        self.fixed = common.Observer("Observer").requires_grad_(False)
        return self


def build(arm,mask):
    return Signed(arm).install()


if __name__=="__main__":
    fit.net = type("SignedGroup",(),dict(ARMS=NAMES,__file__=__file__))
    fit.ARMS = NAMES
    fit.build = build
    fit.train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),"control")
