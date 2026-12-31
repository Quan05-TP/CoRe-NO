"""Compute exterior losses of response operators and matched interventions.

No target-domain answer input. Fit four deletions plus the final law.
All history scores derive from the same exterior packet and proxy centers.
"""
import torch
from . import cov79 as cv,triple80 as tri,polar82 as pol,layout74 as geom
from . import generator81 as gen,adapt74 as ad,design80 as du
from .design80 import rms,ctr

EPS=1.e-60
FAMILY=("Anchor","Triple","Oriented","Differential")
INTERVENTIONS=("Use","Even","Flip","Separate")
ANCHORS=("Pure","Round","Current","History","AKR","Adaptive","Zero")
CORE=(7,6,6,6)
K=sum(CORE)
NAMES=("Confirmed","NoPhase","Inverted","NoCoupling","NoCost","Continuous",
       "Shrink","Unscreened","Nearest","Replay","CurrentOnly","PriorOnly","FullGuard","Zero",
       "Median","Mean","Half","Envelope","Conservative","Local","Deep","HighTrust")


def packet(h,q,g):
    x,y=geom.gather(h,g)
    past=x[:,:,0]
    truth=ctr(y)
    law=cv.bank(g,h.device)
    sig=law.support(h)
    drop=((sig.sum(1,True)-sig)/3.).repeat_interleave(5,1)
    measure=torch.cat((past,q),1)
    power=torch.cat((drop,sig.mean(1,True).expand(-1,q.size(1),-1)),1)
    common=law.predict(0,measure,power)
    simple=ctr(ad.akr(measure,g,0))
    common=torch.cat((common,simple.unsqueeze(-2),
                      (.5*(simple+common[:,:,0])).unsqueeze(-2),
                      torch.zeros_like(simple).unsqueeze(-2)),-2)
    (ht,_,_,_),(nt,_,_,sgp),fit=pol.apply(h,q,g,12)
    nt=torch.cat((ht,nt),1)
    fst,prev,var,sgt=tri.crossfit(h,q,g,24)
    ft=torch.cat((prev,fst),1)[:,:,:,[0,1,2,4]]
    (h2,_,_),(q2,_,_),(w,sc,units)=gen.review(h,q,g)
    g2=torch.cat((h2,q2),1)
    # Six proposals per family and intervention. Differential uses two
    # exposures and three generator fits at a common likelihood temperature.
    def reduce(t):
        return t[...,:2,:].transpose(2,3).flatten(3,4)
    gen0=g2[...,0,:].permute(0,1,4,2,3,5).flatten(3,4)
    anchors=common.unsqueeze(2).expand(-1,-1,4,-1,-1)
    values=ctr(torch.cat((anchors,reduce(ft),reduce(nt),gen0),3))
    features,p=du.signature(measure,g)
    norm=values/p[...,None,None,None]
    raw=rms(norm)
    norm=du.cap(norm,torch.ones_like(p)[...,None],1.35)
    x=truth/p[:,:20,None]
    # Cross-time transport mismatch. Large trends are left visible.
    shp=torch.cat((features,p.log()[...,None]),-1)
    meta=torch.cat((sgt[:,-2:],sgp,sc),-1)
    assert values.shape==(*measure.shape[:2],4,K,16)
    return norm,p,shp,meta,x,raw
