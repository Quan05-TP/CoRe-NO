"""H230. Directional convection and diffusion reference with arbitrary oblique rates.

This is a simulation for development and diagnostics only.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import oblique223 as m,base194 as old,report150 as report
from .registry import table,save,ar
from .report69 import archive
from .design80 import rms,ctr


def cases(i,b=12,sub=40,stable=True):
    n=64
    gen=torch.Generator(device="cuda").manual_seed(224033+i*193)
    rand=lambda *s:torch.rand(*s,device="cuda",dtype=torch.double,generator=gen)
    def data():
        # 128 cells per axis with an independent spatial stencil and 3-stage time update.
        size=128
        dev="cuda"
        w=torch.arange(size,dtype=torch.double,device=dev)*.5-n/2.
        k=1.+(rand(b,7,2)*3.).floor()
        sign=1. if i%2==0 else torch.where(rand(b,7)>.5,1.,-1.)
        phase=(w[:,None]*k[:,:,0,None,None]+w[None]*(k[:,:,1]*sign)[:,:,None,None])*np.pi/32.
        u=((phase+rand(b,7,1,1)*2.*np.pi).sin()*(rand(b,7,1,1)-.5)*.65).sum(1)
        nu=.12+rand(b)*.3
        ax=.17+rand(b)*.72
        ay=.14+rand(b)*.67
        a,b0,c=[z[:,None,None]for z in (nu,ax,ay)]
        lap=lambda z,d:(z.roll(1,d)+z.roll(-1,d)-2.*z)*4.
        grad=lambda z,d:(z.roll(-1,d)-z.roll(1,d))
        def flux(z,v,d):
            w=z.roll(-1,d)
            # Rusanov flux for f(u)=v*u^2/2. Cell spacing 1/2.
            face=(z.square()+w.square())*(v*.25)-v*.5*torch.maximum(z.abs(),w.abs())*(w-z)
            return 2.*(face-face.roll(1,d))
        def fn(z):
            diff=a*(lap(z,1)+lap(z,2))
            if stable:return diff-flux(z,b0,1)-flux(z,c,2)
            return diff-z*(b0*grad(z,1)+c*grad(z,2))
        t=rand(len(u),6).argsort(1)[:,:2]+13
        save=[u[:,::2,::2]]
        for j in range(18):
            for k in range(sub):
                f=fn(u)/sub
                g=fn(u+.5*f)/sub
                h=fn(u-f+2.*g)/sub
                u=u+(f+4.*g+h)/6.
            save.append(u[:,::2,::2])
        arr=torch.stack(save,1)
        row=torch.arange(len(u),device=dev)[:,None,None]
        def read(x,t):
            a,b,c=torch.as_tensor(x,device=dev).T
            return arr[row,t[:,:,None]+c,a+n//2,b+n//2]
        h=read(m.e.d.layout(n)[0],t[:,:1]*0)[:,0]
        q=read(m.e.d.short.l.array(14)[0],t)
        y=read(m.e.d.short.l.TARGET,t)
        if stable:assert arr.isfinite().all()and arr.abs().max()<=arr[:,0].abs().max()+1.e-9
        return h.float(),q.float(),y[:,:,16:]-y[:,:,:16],t,torch.stack((nu,ax,ay),1)
    return data()



def check(i):
    a=cases(i+170,8,20,False)
    h,q,y,t,law=cases(i+170,8)
    f,g,z,t2,c=cases(i+170,8,80)
    assert torch.equal(t,t2)and torch.equal(law,c)
    assert torch.equal(a[3],t)and torch.equal(a[4],law)
    return dict(slot=i,step=40,count=8,failed=int((~torch.isfinite(a[2]).flatten(1).all(1)).sum()),
        delta=float(rms(z-y).max()),relative=float(rms(z-y).sum()/rms(z).sum()))
