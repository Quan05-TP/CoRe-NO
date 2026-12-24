"""Factorial development study with each physical configuration kept whole."""
from pathlib import Path
import json,numpy as np
from . import families as K


def synthetic(root,history):
    layout="Thermal1Now"
    with np.load(root,allow_pickle=False)as z:
        batches={k:z["design_"+k+"_"+layout].reshape(-1,235) for k in K.I.FAMILIES}
    data={k:(v[:,:75],v[:,75+K.I.CORE]) for k,v in batches.items()}
    with np.load(history,allow_pickle=False)as z:
        a=z["v"][1096:]
        data["Pulse"]=a[:,K.I.arrays()[layout]],a[:,-16:]
    return data


def save(path,data,params,training,kind="Likelihood",seed=1150741):
    import torch
    from . import affine as F, ambiguity as A
    torch.set_num_threads(1)
    with np.load(training,allow_pickle=False)as z:
        parts=[torch.as_tensor(z["study_"+k+"_Thermal1Now"])for k in K.I.FAMILIES]
    unit=A.Rule("Thermal1Now",parts,"Full").cpu()
    net,_=F.build("Thermal1Now",kind)
    net.load_state_dict(torch.load(params/(kind+str(seed)+".pt"),weights_only=True,map_location="cpu"))
    net.eval()
    cache={}
    with torch.no_grad():
        for k,(x,y) in data.items():
            rows=[]
            for a in torch.as_tensor(x).split(320):
                e,u,d,props,rate=unit.cues(a)
                pr,s,m,v,w,l,g,t,r=net.details(a)
                part=[e,u.flatten(1),d.flatten(1),props,rate,pr[:,net.core]/40.,
                      m[:,net.core]/40.,r[:,net.core]/40.,t,net.probability(F.canonical(a)[0])]
                rows.append(torch.cat(part,1).numpy())
            cache[k]=np.concatenate(rows)
            cache[k+"_answer"]=y
            cache[k+"_input"]=x
            print(k,cache[k].shape,flush=True)
    np.savez(path,**cache)


def split(d):
    e,u,second,props,rate,h,m,s,t,w=np.split(d,[4,68,132,136,137,153,169,185,186],1)
    return e,u.reshape(-1,4,16),second.reshape(-1,4,16),props,rate,h,m,s,t,w


def risk(y,p):
    loss=lambda a:np.sqrt(np.mean(a*a,-1)).mean()
    return 100.*(1.-loss(p-y)/loss(y))


def signs(y,p,paired=False):
    def measure(z):
        if paired:
            return np.diff(z.reshape(-1,2,16),axis=1)
        a,b,c,d=z.reshape(-1,4,16).transpose(1,0,2)
        return np.stack([b-a+d-c,a+b-c-d,b-a+c-d],1)
    sq=lambda a:np.mean(measure(a)**2,axis=(0,2))
    return 100.*(1.-sq(p-y)/sq(y))
