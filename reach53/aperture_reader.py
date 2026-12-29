"""A common reader for six purchases. Only paid (value, coordinate) pairs enter."""
from functools import lru_cache
import torch
from torch import nn
import numpy as np
from .operator import Update,dense
from .frames import objective_pair,risk
from .aperture import GAPS,design,catalog
from .aperture_source import choose

ARMS=("Chord","Neighbor","SelfScale","FullSlope","RawChart","PlainHead","NoChart","Gated")


@lru_cache(maxsize=1)
def precompute():
    # For every value, the nearest two other stations at this instant
    # and the nearest distinct time measured at the same location.
    tables=catalog()
    rows=[]
    for g in GAPS:
        for plan in design(g):
            xy=plan[:,:2]
            time=plan[:,2]
            r=np.linalg.norm(xy[:,None]-xy[None],axis=-1)
            dt=time[:,None]-time[None]
            # The asymmetric landmark moves between charts, so keep it
            # in the raw path and omit it from spatial derivatives.
            spatial=np.ones(75,dtype=bool)
            spatial[[8,17,26]]=False
            valid=(dt==0)&(r>0)&spatial[None]
            neighbor=np.argsort(np.where(valid,r,np.inf),axis=1,kind="stable")[:,:2]
            past=np.argmin(np.where((r==0)&(dt!=0),abs(dt),np.inf),axis=1)
            b=np.arange(len(plan))
            f=[]
            for i in range(2):
                a=neighbor[:,i]
                assert np.all(r[b,a]>0.)and np.all(dt[b,a]==0)
                f.append((np.eye(75)-np.eye(75)[a])*spatial[:,None]/r[b,a,None])
            assert np.all(dt[b,past]!=0)and np.all(r[b,past]==0)
            f.append((np.eye(75)-np.eye(75)[past])/dt[b,past,None])
            rows.append(np.stack(f).reshape(-1,75).T)
    z=np.stack(rows)
    sec=z[:,:,150:]
    cross=z[:,:,:150].reshape(len(z),75,2,75).transpose(0,2,1,3)
    grad=sec[:,None]@cross
    tables["directions"]=np.concatenate((z,grad.transpose(0,2,1,3).reshape(len(z),75,150)),2)
    return tables


def normalize(v):
    u=v-v.mean(1,True)
    size=u.square().mean(1,True).clamp_min(1.e-28).sqrt()
    return u/size,size


def scale(x,minimum=.002):
    return (x.square().mean(-1,keepdim=True)+minimum*minimum).sqrt()


class Chord(nn.Module):
    def __init__(self,name,d=192):
        super().__init__()
        self.name=name
        assert name in ARMS
        for k,q in precompute().items():
            self.register_buffer(k,torch.as_tensor(q,dtype=torch.long if q.dtype.kind=='i'
                                                 else torch.float32),persistent=False)
        if self.name=="Gated":
            self.net=nn.Sequential(nn.Linear(680,448),nn.LayerNorm(448),nn.SiLU(),
                nn.Linear(448,896),nn.GLU(),nn.LayerNorm(448),nn.Linear(448,16))
            return
        self.raw=nn.Linear(450,d,bias=False)
        self.edge=nn.Linear(75,d,bias=False)
        self.even=nn.Sequential(nn.Linear(2*d+230,d),nn.LayerNorm(d),nn.SiLU())
        self.mid=Update(d)
        self.end=Update(d)
        self.direct=nn.Linear(d,16,bias=False)
        self.route=nn.Linear(d,16,bias=False)
        self.logits=dense(d,96,16)

    def charts(self,p):
        assert p.ndim==2 and p.shape[1]==77
        n=len(p)
        x,u=normalize(p[:,:75])
        code=p[:,75].long()
        step=p[:,76:77].log()*.25
        # A fixed pilot scale is shared between paired purchases.
        pilot=x[:,:27].reshape(n,3,9)
        pilot_delta=pilot.diff(dim=1).flatten(1)
        v=scale(pilot_delta)
        order=self.order.index_select(0,code)
        pos=self.meta.index_select(0,code)
        c=x[:,None].expand(-1,8,-1).gather(2,order)
        op=self.directions.index_select(0,code)
        h=torch.bmm(c,op)
        leading,dtime,trans=h.split((150,75,150),-1)
        if self.name=="SelfScale" or getattr(self,"scale_paid",False):v=scale(dtime[:,0])
        dtime=dtime/v[:,None]
        trans=trans/v[:,None]
        k=scale(leading,.02)
        j=scale(trans,.02)/scale(dtime,.08)
        tang=leading/k
        vel=trans/j
        if self.name=="Neighbor":vel=vel*0.
        if self.name=="RawChart":vel,tang=vel*0.,tang*0.
        feat=torch.cat([c,dtime,tang,vel],-1)
        info=torch.cat((pos.flatten(2),.5*k.log(),.5*j.log(),
            scale(dtime).log()*.5,torch.cat([step,v.log()*.25],1)[:,None].expand(-1,8,-1)),2)
        return feat,info,dtime,j,u*v

    def back(self,z):
        return z.gather(2,self.revert[None].expand_as(z))

    def estimate(self,p):
        f,g,delta,j,unit=self.charts(p)
        if self.name=="Gated":
            a=self.net(torch.cat((f,g),-1))-self.net(torch.cat((-f,g),-1))
            body=.5*self.back(a).mean(1)
        else:
            x=self.raw(f)
            t=self.edge(delta)
            state=self.even(torch.cat((x.square().log1p(),(x*t).asinh(),g),-1))
            for layer in (self.mid,self.end):x,state=layer(x,state,"NoProduct")
            estimates=self.back(self.direct(x)+self.route(t*(1.+state.tanh())))
            logits=self.back(self.logits(state))
            if self.name=="NoChart":body=estimates[:,0]+0.*logits.mean(1)
            else:body=(estimates*logits.softmax(1)).sum(1)
        scale_factor=j[:,0].clamp(.04,2.).sqrt()
        if self.name=="FullSlope":scale_factor=scale_factor.square()
        if self.name in ("PlainHead","RawChart"):scale_factor=scale_factor*0.+1.
        dc=body.mean(1,True)
        return dc+(body-dc)*scale_factor,unit

    def forward(self,p):
        a,b=self.estimate(p)
        return a*b


def objective(net,batch,weight=.36):
    y=batch[:,-17:-1]
    p=choose(batch[:,:-1],batch[:,-1].long())
    out,scale=net.estimate(p)
    y,b=objective_pair(y,out,scale)
    a=risk(y-y.mean(-1,True),b-b.mean(-1,True))
    return (.8*a+.2*risk(y,b)).mean()
