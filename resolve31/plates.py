"""Solenoidal, zero-slip variant of the three-dimensional source.

The odd extension imposes zero normal velocity via the sine basis.
Set both tangential traces to zero using the minimum energy correction
*within* the solenoidal velocity space. Modes with even and odd vertical
wave number decouple, since their traces at the plates have the same
and the opposite sign, respectively.
"""
import torch
from . import convection as C
from escape30 import curriculum


class Plates(C.Cell):
    def reset(self):
        super().reset()
        # For fixed horizontal k the tangential block of the projector
        # is I - kk^T / (|k|^2 + kz^2). Sum over each parity and solve
        # for its two trace multipliers. The omitted zero mode stays zero.
        s=self.H
        for j in range(2):
            mask=self.filter*(s.remainder(2)==j)
            weights=mask*(1.+(s>0.).float())
            a=weights.sum(-1,keepdim=True)
            b=(weights*self.lapinv).sum(-1,keepdim=True)
            h=self.k[:,:2,:,:,:1]
            trace=(h*h).sum(1,keepdim=True)
            alpha=(1./a.clamp_min(1.))
            beta=b*alpha/(a-b*trace).clamp_min(1.e-5)
            self.assign("m"+str(j),mask)
            self.assign("w"+str(j),weights)
            self.assign("a"+str(j),alpha)
            self.assign("b"+str(j),beta)
        self.q.copy_(self.close(self.q))

    def multiplier(self,v,h,w,alpha,beta):
        u=(w*v).sum(-1,keepdim=True)
        return alpha*u+beta*h*(h*u).sum(1,keepdim=True)

    def close(self,z):
        h=self.k[:,:2,:,:,:1]
        v=z[:,:2]
        u=self.multiplier(v,h,self.w0,self.a0,self.b0)
        q=self.multiplier(v,h,self.w1,self.a1,self.b1)
        h0=u*self.m0+q*self.m1
        tangential=torch.cat([h0,0.*z[:,2:3]],1)
        flow=self.project(z[:,:3]-tangential)
        return torch.cat([flow,z[:,3:]],1)*self.filter

    def update(self):
        dt=self.time
        damp=(-.5*dt*self.beta*self.diss).exp()*self.filter
        a=self.close(self.q*damp)
        b=self.close(a+dt*self.rhs(a))
        c=.5*(a+b+dt*self.rhs(b))*damp
        self.q.copy_(self.close(self.evenodd(c)))

    def error(self):
        v=self.real(self.q)
        walls=v[...,::self.m]
        div=(self.k*self.q[:,:3]).sum(1)
        return float(walls.abs().max()),float(div.abs().max()/self.q.abs().max())


@torch.no_grad()
def generate(mode,n,device,seed,batch=32,side=24,h=16,labels=False,quiet=True):
    assert n%batch==0
    with curriculum.exact():
        cell=Plates(batch,device,seed,side,h)
        out=[]
        for j in range(n//batch):
            args=((112,227,418,672)[j%4],(5,16,29,34,8,22,40)[j%7])
            out.append(cell.read(mode,*args))
            if not quiet and j%8==7:
                print("wall",j+1,cell.error(),flush=True)
        fields,orient=map(torch.cat,zip(*out))
    assert max(cell.error())<5.e-5
    return (fields,orient)if labels else fields


def test():
    from .learn import MODE
    torch.set_num_threads(1)
    for device in ["cpu"]+(["cuda"]if torch.cuda.is_available()else []):
        a=Plates(4,device,538502,24,16)
        z=a.close(a.q.clone())
        assert ((z-a.q).abs().max()/a.q.abs().max())<2.e-6
        assert max(a.error())<5.e-5
        b=Plates(4,device,538502,24,16)
        b.step=b.update
        x,ix=a.read(MODE,10,1)
        y,iy=b.read(MODE,10,1)
        assert torch.equal(ix,iy) and torch.equal(x,y)
        print(device,a.error(),x.shape,float(x.abs().max()),flush=True)
        assert max(a.error())<5.e-5


if __name__=="__main__":test()
