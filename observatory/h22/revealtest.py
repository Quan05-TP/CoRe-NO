"""Score realized early-to-late gains, conditional on the early trace.

Development only, with neither deployment inputs nor deployment labels.
The simulator shards marked 'design' are separate from fits and choices.
"""
import numpy as np
import torch
from . import bank as B,screen,reveals as R
from ..h15.source import norm,rms

def gain(truth,v):
    return (1.-rms(v-truth).sum()/rms(truth).sum())*100.

def evaluate(mu,v):
    mu=mu.double().reshape(-1)
    v=v.double().reshape(-1)
    k=max(1,len(v)//4)
    a=torch.argsort(mu)
    x=mu-mu.mean()
    y=v-v.mean()
    c=(x*y).sum()/(x.norm()*y.norm()).clamp_min(1.e-15)
    return [float(t)for t in (mu.mean(),v.mean(),c,v[a[-k:]].mean()-v[a[:k]].mean(),
           (mu-v).square().mean(),v.square().mean(),(mu.sign()==v.sign()).double().mean())]

@torch.no_grad()
def assay(model,x,y):
    z,s=norm(x)
    past,head,harm=map(torch.cat,zip(*(model.early(q)for q in x.split(128))))
    act=torch.cat([model.field(q)for q in z.split(128)])*s
    control=act[:,model.central]
    truth=y[:,:16]
    result=[]
    for j in range(2):
        old=past[:,j,model.central]
        q=R.value_pair(old,control,truth)
        record=dict(core=[evaluate(head[:,j,u],q[:,u])for u in range(2)],
                gain=[float(gain(truth,f))for f in [old,control]],count=len(x))
        if y.shape[1]==516:
            field=y[:,16:]
            init=past[:,j]
            zones=R.depth_value(init,act,field,model.shell)
            record["shell"]=[evaluate(head[:,j,2+u],zones[:,u])for u in range(10)]
            sig=lambda f:R.signature(f,model.harmonic)
            charge=R.value_pair(sig(init),sig(act),sig(field)).flatten(1)
            record["moment"]=[evaluate(harm[:,j,u],charge[:,u])for u in range(10)]
        result.append(record)
    return result

@torch.no_grad()
def verify(model,hist,cross,mode):
    data=dict(hist)
    for name in screen.KINDS:
        data["design."+name]=screen.read(cross,name,"design",mode)
    return {k:assay(model,x,y)for k,(x,y)in data.items()}
