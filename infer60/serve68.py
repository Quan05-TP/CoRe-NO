"""A single cached H68 predictor, independent of the scoring grid.

No evaluator and no access to targets. Historical values are paid in
advance. The decision accepts exactly one 27-scalar pilot per query and
the response receives only its 75-scalar packet. The input layouts are
the original six. The packet repays the same pilot, not 27 extra reads.
"""
import torch
from . import bank68 as bank, adapt68 as rule


def proposed(fit,y,a,mode="Both"):
    """Compute only the average-risk fit needed by Screened."""
    cy,_=fit.use(y)
    cr,_=fit.use(y-a)
    cv={k:bank.join(cy[k],cr[k],a) for k in cy}
    w=bank.weights(cv,y,mode=mode,robust=False)[0]
    return w,{k:bank.mix(w,u) for k,u in cv.items()}


def response(fit,x,y,a,b,w):
    m,scale,_=fit.query(x)
    def predict(v):return (m@(v/fit.scale)[:,None]).transpose(1,2)*scale.unsqueeze(-2)
    return bank.mix(w,bank.join(predict(y),predict(y-a),b))


class Cached:
    """Reusable per-layout response fit. Each row is one independent hole."""
    def __init__(self,plan,x,y,a):
        assert x.shape==(len(y),32,75) and y.shape==a.shape==(len(y),32,16)
        self.fit=bank.Bank(x,plan)
        self.y,self.a=y,a
        self.w,cv=proposed(self.fit,y,a)
        self.step=rule.guard(cv,y,a)[0]
        # Query inference needs the bank, but no validation matrices.
        self.fit.cv.clear()

    def read(self,x,b):
        assert x.ndim==3 and x.shape[0]==len(self.y) and x.shape[-1]==75
        assert b.shape==(*x.shape[:2],16)
        s=response(self.fit,x,self.y,self.a,b,self.w)
        angle,mag,_=rule.shift(self.fit.x,x)
        return b+((angle*mag)*self.step)[...,None]*bank.center(s-b)


def inner(plan,x,y,a):
    """The canonical crossfit without the unused robust optimization."""
    v,t,c=map(bank.split_half,(x,y,a))
    def flip(z):return z.reshape(-1,2,*z.shape[1:]).flip(1).reshape_as(z)
    u,h,b=map(flip,(v,t,c))
    fit=bank.Bank(u,plan,geometry=False)
    w,cv=proposed(fit,h,b,"Inner")
    forecast=response(fit,v,h,b,c,w)
    d=bank.center(cv["Time"]-b)
    ref=bank.center(h-b)
    steps=h.new_tensor([j/8. for j in range(9)])
    risk=bank.size(ref[:,:,None,:]-steps[:,None]*d[:,:,None,:])
    mean=bank.size(bank.center(h)).mean(1,True).clamp_min(bank.TINY)
    delta=(risk[:,:,:1]-risk).unflatten(1,(4,4)).mean(2)/mean[:,None]
    quality=.82*delta.mean(1)+.18*delta.amin(1)-.002*steps.square()
    level=steps[quality.argmax(1,True)]
    angle,amplitude,_=rule.shift(u,v)
    moved=c+(level*angle*amplitude)[...,None]*bank.center(forecast-c)
    return bank.size(bank.center(y-bank.unsplit(moved)))


class Decision:
    def __init__(self,plans,x,y,a):
        assert x.shape==(len(y),32,6,75) and a.shape==(len(y),32,6,16)
        assert y.shape==(len(y),32,16)
        self.past=x[:,:,0,:27]
        self.y=y
        self.loss=torch.stack([inner(plan,x[:,:,j],y,a[:,:,j])for j,plan in enumerate(plans)],2)

    def choose(self,pilot,prior):
        assert pilot.ndim==3 and len(pilot)==len(self.y) and pilot.shape[-1]==27
        assert prior.shape==(*pilot.shape[:2],6)
        scores=rule.design(self.loss,self.y,self.past,pilot,prior)[0][0]
        return scores.argmax(-1),scores


class Online:
    """All six offline fits, one online purchase. No unused packet required."""
    def __init__(self,plans,x,y,a):
        assert len(plans)==6
        self.decide=Decision(plans,x,y,a)
        self.banks=[Cached(plan,x[:,:,j],y,a[:,:,j])for j,plan in enumerate(plans)]

    def choose(self,pilot,prior):return self.decide.choose(pilot,prior)

    def read(self,action,x,b):
        # All queries in this batch chose a common action. Other actions
        # can be served by separate calls. No truth or alternate readings.
        if type(action)!=int or action not in range(6):raise ValueError(action)
        return self.banks[action].read(x,b)
