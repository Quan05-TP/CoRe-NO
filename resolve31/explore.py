"""Ablate source identification on development data only."""
import torch
from . import walls as W,extended as E,pilot_transfer as U,check as K,pilot as P
from . import coupling as D,family as F
from escape30 import stage,curriculum
from .validation import diagnostic


def dictionary(folder):
    x,y=E.X.read(folder,"memory")
    # Draw new independent media and starting states for every added law.
    z=(E.carrier.generate(P.MODE,512,"cuda",319820),
       E.crossflow.generate(P.MODE,512,"cuda",319821))
    cell=P.cached(folder,"mem3d319822",lambda:E.convection.generate(
           P.MODE,384,"cuda",319822,batch=32,h=16))
    tx,ty=E.rows(torch.cat((*z,cell)).flatten(0,1))
    return D.prepare((torch.cat((x,tx)),torch.cat((y,ty))),(*F.LOCAL,512,512,384))


def extend(a,bank):
    x,y,h=a
    return x,y,(*h[:-1],torch.cat([h[-1],D.read(x,bank)],1))


def examples(folder):
    bank=dictionary(folder)
    train,cal,test,k=W.data(folder)
    return extend(train,bank),extend(cal,bank),extend(test,bank),k


def summary(k,value,t):
    short=k.clone()
    short[(k>=15)&(k<19)]=15
    short[(k>=19)&(k<21)]=16
    short[k>=21]=17
    return K.summary(value,t,k)+K.summary(value,t,short)[-3:]


@torch.no_grad()
def study(folder,dirs=("full",),seeds=P.SEEDS,styles=("Adaptive","Coupled"),check=False):
    torch.set_num_threads(1)
    with curriculum.exact():
        (x,y,h),cal,(v,t,q),labels=examples(folder)
        print("support",len(x),len(v),q[-1].shape,flush=True)
        for mode in dirs:
            for seed in seeds:
                net=P.restore(folder/mode,seed,"LiftNative")
                f=stage.fields(net,x)[2]
                raw,score,g=stage.fields(net,v)
                for which in styles:
                    lib=U.fit(f,h,y,which)
                    pred,_,_,_,d,u=U.run(g,q,lib,which)
                    print("contrast",mode,seed,which,summary(labels,pred,t),flush=True)
                    if check:
                        b=diagnostic(net,cal,lib,pred,g,raw,score,v,q,t,which)
                        print("brier",mode,seed,which,b,flush=True)
