"""A synthetic source with instantaneous long-range coupling.

Simulate a plume beneath a cold lid, with varying mean vertical profile,
horizontal shift and timescale. A sine/cosine Stokes solve with a smooth
stream-function taper gives a divergence-free velocity. A bounded
Courant number controls the explicit transport step. This is a simplified
infinite-Prandtl analog. It does not replicate a viscoplastic code.
"""
import math
import torch
import numpy as np
from continuum25 import intake as I
from escape30 import rollout as R,curriculum


class Plumes:
    def __init__(self,batch,device,seed,n=48,m=40):
        self.b,self.n,self.m=batch,n,m
        self.device=device
        self.g=torch.Generator(device=device).manual_seed(seed)
        ten=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
        self.x=ten((np.arange(n)+.5)/n)[None,:,None]
        self.z=ten((np.arange(m)+.5)/m)[None,None,:]
        self.xq=ten(R.binning(n))
        self.zq=ten(R.binning(m//2*2)).T.contiguous()
        self.i=ten(np.arange(1,n//2+1))[None,:,None]*math.pi
        self.j=ten(np.arange(1,m//2+1))[None,None,:]*math.pi
        self.hx=torch.cos(self.x.transpose(1,2)*self.i).contiguous()
        self.vz=torch.sin(self.z.transpose(1,2)*self.j).contiguous()
        self.sx=torch.sin(self.x.transpose(1,2)*self.i).transpose(1,2).contiguous()
        self.cz=torch.cos(self.z.transpose(1,2)*self.j).transpose(1,2).contiguous()
        self.init()
        self.run=self.trace()

    def u(self,lo=0.,hi=1.):
        return lo+(hi-lo)*torch.rand(self.b,1,1,device=self.device,generator=self.g)

    def put(self,name,t):
        if hasattr(self,name):getattr(self,name).copy_(t)
        else:setattr(self,name,t.contiguous())

    def init(self):
        s=self.u
        x,z=self.x,self.z
        a=s(1.28,2.57)
        cold=s(.12,.38)
        c=s(.43,.57)
        width=s(.045,.158)
        depth=s(.72,.965)
        top=s(.085,.18)
        hot=s(.67,.86)
        end=s(.09,.25)
        # Piecewise conductive background and lower thermal boundary.
        profile=top+(hot-top)*(z/cold).clamp_max(1.)+end*(z-cold).clamp_min(0.)/(1.-cold)
        p=(z-depth)/s(.049,.22)
        axis=c+s(-.09,.09)*(z-depth)
        main=(((x-axis)/width).square()+p.square())-.68
        warm=torch.sigmoid(-main*s(.96,8.))*s(.042,.273)
        hh=((x-axis)/s(.021,.07)).square()
        core=torch.sigmoid((z-depth)*37.)*torch.exp(-hh)*s(.0,.19)
        zz=torch.sin(z*math.pi)
        perturb=zz*torch.cos(x*math.pi*(s(2.,7.).floor()))*s(.0,.008)
        temp=profile+warm+core+perturb
        self.put("temp",temp)
        self.put("upper",top)
        self.put("lower",end+hot)
        k=self.i/a
        r=k/(k.square()+self.j.square()).square()*4./(self.m*self.n)
        self.put("hxk",k)
        self.put("response",r)
        t=s(.015,.084)
        shield=torch.sigmoid((z-cold*s(.64,1.15))/t)
        self.put("shield",shield)
        self.put("grad",shield*(1.-shield)/t)
        self.put("aspect",a)
        self.put("dt",s(.015,.079))
        self.put("alpha",s(.00007,.0017))
        self.put("mobility",s(120.,780.))
        self.put("clip",s(.054,.238))

    def velocity(self,T):
        # Omit the horizontally constant component, whose entire
        # buoyancy force is balanced by pressure.
        q=(self.hx@(T-T.mean(1,keepdim=True))@self.vz)*self.response
        w=-(self.hx.transpose(1,2)@(q*self.hxk)@self.vz.transpose(1,2))*self.shield
        u=self.sx@((q*self.j)@self.cz*self.shield+(q@self.vz.transpose(1,2))*self.grad)
        return u,w

    def step(self):
        x=self.temp
        u,w=self.velocity(x)
        a=self.n/self.aspect
        b=self.m
        # Neumann sides and Dirichlet top/bottom via ghost cells.
        h=torch.cat([x[:,:1],x,x[:,-1:]],1)
        v=torch.cat([2.*self.upper-x[:,:,:1],x,2.*self.lower-x[:,:,-1:]],2)
        p=(h[:,2:]-h[:,:-2])*(.5*a)
        q=(v[:,:,2:]-v[:,:,:-2])*(.5*b)
        dp=h[:,2:]+h[:,:-2]-2.*x
        dq=v[:,:,2:]+v[:,:,:-2]-2.*x
        # Saturate the speed by one constant in each domain. Do not
        # alter the direction of the velocity at individual locations.
        peak=(u.abs()*a+w.abs()*b).amax((1,2),keepdim=True)
        rate=self.mobility/(1.+peak*self.mobility/(self.clip*b))
        dt=torch.minimum(self.dt,.52/(peak*rate+2.*self.alpha*(a*a+b*b)))
        rhs=self.alpha*(dp*a*a+dq*b*b)-rate*(u*p+w*q)
        # Mild slope-dependent numerical diffusion on sharp fronts.
        diff=.5*rate*(dp*u.abs()*a+dq*w.abs()*b)
        x.add_(dt*(rhs+diff))

    def trace(self):
        if self.temp.device.type!="cuda":return self.step
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):self.step()
        torch.cuda.current_stream().wait_stream(s)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=s):self.step()
        return graph.replay

    def read(self,mode,warm,sub):
        self.init()
        i,j,t=torch.as_tensor(I.sites()[I.arrays()[mode]],device=self.device).long().T
        for _ in range(warm):self.run()
        base=self.temp.clone()
        clock=self.dt.clone()
        motion=self.mobility.clone()
        speed=self.u(.07,.41)
        width=self.u(.15,.56)
        parts=[]
        # Counterfactual mobility and cadence at the same current state.
        for a in (-1.,1.):
            self.mobility.copy_(motion*(1.+speed*a))
            for b in (-1.,1.):
                self.temp.copy_(base)
                self.dt.copy_(clock*(1.+width*b))
                series=[self.xq@self.temp@self.zq]
                for _ in range(6):
                    for _ in range(sub):self.run()
                    series.append(self.xq@self.temp@self.zq)
                d=torch.stack(series,1)
                x=d[:,4+t,i,j]
                y=torch.diff(d[:,2:,8:12,5:15],dim=1).flatten(1)
                parts.append(torch.cat([x,y],1))
        q=torch.stack(parts,1)
        assert q.shape==(self.b,4,235) and torch.isfinite(q).all() and q.abs().max()<2.
        return q


@torch.no_grad()
def generate(mode,n,device,seed,batch=256,grid=(48,40)):
    assert n%batch==0
    with curriculum.exact():
        engine=Plumes(batch,device,seed,*grid)
        out=[]
        for j in range(n//batch):
            out.append(engine.read(mode,(12,34,85,153,212,110,44)[j%7],(1,2,4,7)[(j//2)%4]))
        return torch.cat(out,0)
