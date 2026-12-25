"""Approximate inverse trajectory generator with hidden cross-plane motion.

This is a kinematic source model for thermal transport. Compose smooth
incompressible rolls with axes at right angles. The exact dynamics of
each roll in its active plane is Hamiltonian. A midpoint trace
approximates the inverse flow map. The initial tracer is stratified,
with coherent tongues and small scale fluctuations at the plates. No
field group code is passed to the learned estimator.
"""
import torch
import math
from inverse29.generators import Draw
from escape30.curriculum import exact


class Roll(Draw):
    def roll(self,n,axis):
        a=self.span(n,.39,1.52)
        k=math.pi*2.*torch.floor(self.span(n,1.,4.))
        l=math.pi*torch.floor(self.span(n,1.,2.7))
        b=math.pi*2.*torch.floor(self.span(n,0.,2.45))
        p=self.span(n,-math.pi,math.pi)
        j=self.span(n,-math.pi,math.pi)
        return axis,a,k,l,b,p,j

    def back(self,pos,flow,step):
        x,y,z=pos
        axis,a,k,l,b,p,j=flow
        if axis:x,y=y,x
        factor=step*a*(.75+.25*torch.cos(b*y+j))
        u=x*k+p
        v=z*l
        # -d psi / dz, d psi / dx. The time scale uses the
        # vertical velocity. Fixed plates at z=0 and z=1.
        h=z+.5*factor*torch.cos(u)*torch.sin(v)
        g=x-.5*factor*(l/k)*torch.sin(u)*torch.cos(v)
        x=x-factor*(l/k)*torch.sin(k*g+p)*torch.cos(l*h)
        z=z+factor*torch.cos(k*g+p)*torch.sin(l*h)
        return (y,x,z) if axis else (x,y,z)

    def generate(self,n,only=None):
        face=self.unit(n)<.5
        if only is not None:face=torch.full_like(face,only=="vertical")
        u=.5+self.sign(n)*self.x/20.
        v=.5+self.sign(n)*self.y/20.
        z0=self.span(n,.245,.755)
        x=u
        y=torch.where(face,self.unit(n),v)
        z=torch.where(face,v,z0)
        # Two speeds, crossed with a change in sampling period.
        cross=self.span(n,.04,1.42)*(1.+self.types*self.span(n,.08,.52))
        freq=self.span(n,-4.85,-2.16).exp()*(1.+self.steps*self.span(n,.04,.38))
        lag=freq*self.t
        pair=[self.roll(n,j%2)for j in range(4)]
        for _ in range(6):
            for r in pair:
                x,y,z=self.back((x,y,z),r,(cross if r[0] else 1.)*(lag/10.))
        # A stochastic temperature field with a well mixed center or a
        # broader background gradient, depending on the source draw.
        v=(z-.5)*math.pi
        base=.5-self.span(n,-.06,.42)*(z-.5)
        width=self.span(n,.031,.19)
        layer=(.5-z.abs()/width).sigmoid()-(.5-(z-1.).abs()/width).sigmoid()
        base=base+self.span(n,.095,.48)*layer
        carrier=0.
        for i in range(12):
            k=torch.round(self.normal(n)*self.span(n,1.,3.6))
            l=torch.round(self.normal(n)*self.span(n,1.,3.6))
            j=self.normal(n)*self.span(n,.35,3.)
            drift=(self.normal(n)*self.span(n,0.,.57))*lag
            arg=math.tau*(x*k+l*y)+j*v+self.span(n,-math.pi,math.pi)+drift
            power=(1.+k.square()+l.square()+j.square()).pow(self.span(n,-.69,-.26))
            carrier=carrier+self.normal(n)*power*torch.cos(arg)
        q=torch.tanh(carrier*self.span(n,.5,3.4))
        field=base+torch.cos(v)*self.span(n,.035,.21)*q
        return self.observe(field,self.span(n,.77,1.25),self.span(n,-.12,.12),freq*.003)


@torch.no_grad()
def generate(mode,n,device,seed,batch=512,only=None):
    assert n%batch==0
    with exact():
        solver=Roll(mode,device,seed)
        rows=torch.cat([solver.generate(batch,only)for _ in range(n//batch)])
        assert rows.shape==(n,4,235)
        assert torch.isfinite(rows).all() and rows.abs().max()<2.
        return rows
