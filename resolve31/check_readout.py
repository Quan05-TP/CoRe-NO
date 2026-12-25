"""Measure risk and directional recovery on simulation and past releases."""
from . import readout as R,transfer as U,extended as E,pilot as P,check as K
import numpy as np
import torch
from escape30 import stage,curriculum
from inverse29.stage import joined,subset


def met(folder,name,key="reach"):
    return E.records(E.X.key(folder),name+"_"+key,(key,))[0]


def path(net,batch):
    x,y,h=batch
    return stage.fields(net,x)[2],y,h


def binned(p,y,labels,score):
    yes=((p-y).norm(dim=-1)<y.norm(dim=-1)).double()
    def summary(k):
        return [round(float(x),4)for x in (yes[k].mean(),score[k].mean(),
                (yes[k]-score[k]).square().mean())]
    return [summary(labels==k)for k in labels.unique()]


def statistics(k,p,y,labels):
    print(k," ".join(str(v)for v in K.summary(p,y,labels)),flush=True)


def features(f,y,h,lib,aux,style=U.MODE):
    p,_,_,_,d,_=U.run(f,h,lib,style)
    z=R.signature(h,aux,p,d,f)
    return z,p,d


@torch.no_grad()
def evaluate(folder,models=("LiftNative",),seeds=P.SEEDS[:1]):
    torch.set_num_threads(1)
    with curriculum.exact():
        fit,cal,test,labels=E.data(folder)
        def rdata(*ns):return torch.cat([met(folder,j)for j in ns])
        r=rdata("evaluate","trials","released")
        c=rdata("cal")
        d=rdata("fit","more")
        print("loaded",r.shape,c.shape,d.shape,flush=True)
        for seed in seeds:
            for key in models:
                net=P.restore(folder/"full",seed,key)
                f,b,h=path(net,fit)
                a,bt,hc=path(net,cal)
                v,y,g=path(net,test)
                lib=U.fit(f,h,b,U.MODE)
                z,p,stats=features(v,y,g,lib,r)
                t,q,_=features(a,bt,hc,lib,c)
                print("measured",seed,key,flush=True)
                statistics("base",p,y,labels)
                target=R.derivative(q,bt,hc[0][:,:1])
                for neurons,lam in ((256,.32),(512,.16),(1024,.08),(1024,.4)):
                    state=R.learn(t,target,neurons,lam)
                    pred,nov=R.evaluate(z,state)
                    print("event",neurons,lam,binned(p,y,labels,pred[:,-1].clamp(0.,1.)),flush=True)
                    for eps in (0.,-.025,.04):
                        a0=R.root(pred,eps)
                        statistics(str((neurons,lam,eps)),p*a0,y,labels)
                    for minval in (.2,.5,.75):
                        alpha=minval+(1.-minval)*R.root(pred)
                        statistics(str(("mix",neurons,lam,minval)),p*alpha,y,labels)
                del net
