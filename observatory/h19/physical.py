"""A bounded target-free weighting rule for learning the geometric response.

The per-source weight is the observed standard deviation divided by
the fit-only average RMS of Y. Bundle divides all labels by that same
per-trajectory observed standard deviation. The resulting principal
loss for Real matches the validation functional exactly, up to floors.
"""
import torch,math
from ..h15 import operator
from ..h15.source import norm,rms
from ..h18 import losses

def factors(x,y,kind):
    s=norm(x)[1]
    level=rms(y)
    if kind=="Relative":return 1./(.25+level/s)
    if kind=="One":return s*0.+1.
    if kind=="Real":return s/level.mean()
    if kind=="Bound":
        w=s/level.mean()
        # Soft clip observed scale at a training-fold adaptive level.
        return 8.*w/(w+8.)
    if kind=="Mid":return (s/level.mean()).sqrt()
    raise ValueError(kind)

def rows(data,npaired,kind,full=True):
    if full:t=losses.dense_rows(data,npaired)
    else:t=data["fit"]
    out=[]
    for x,y in t:
        scale=norm(x)[1]
        f=factors(x,y[:,:16],kind)
        # Keeping the objective at 1 for a zero prediction prevents
        # trivial objective scaling in comparisons between losses.
        mu=(f*(rms(y[:,:16])/scale)).mean().clamp_min(1.e-7)
        w=f/mu
        add=w*scale
        v=torch.cat([y[:,:-1],add,y[:,-1:]],1)if full else torch.cat([y,add],1)
        out.append((x,v))
    return out

def learn(model,z,y,count,links,kind):
    if not count:
        return (rms(model(z)-y[:,:16])*y[:,16:17]).mean()
    p,f=losses.fields(model,z,count)
    risk=(rms(p-y[:,:16])*y[:,516:517]).mean()
    target=y[-count:,16:516].reshape(count,5,100)
    pred=f.reshape(count,5,100)
    aux=operator.objective(pred,target)
    dt=operator.objective(pred[:,2:]-pred[:,1:-1],target[:,2:]-target[:,1:-1])
    cost=risk+.39*aux+.10*dt
    if links:
        _,con=losses.paired(pred[-links:],target[-links:],y[-links:,-1])
        cost=cost+.62*con
    return cost
