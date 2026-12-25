"""A source bank of independent wave integrations in random media.

One quartet shares a medium, pulse and receiver center across two
apertures and two observation times. The forward grid and domain are
different from the test solver. Nothing indexes a target file.
"""
import math
import torch
from continuum25 import intake as I
from escape30 import soundcheck as S, curriculum

N,M=192,160


def stencil(n,device,mirror):
    mat=torch.zeros(n,n)
    kernel=S.kernel("cpu")
    for r in range(-4,5):
        j=torch.arange(max(0,-r),min(n,n-r))
        mat[j,j+r]+=kernel[4+r]
        if mirror and r<0:
            j=torch.arange(-r)
            mat[j,-r-j]-=kernel[4+r]
    return mat.to(device)


class Scatter:
    def __init__(self,batch,device,seed):
        self.n=batch
        self.device=device
        self.generator=torch.Generator(device=device).manual_seed(int(seed))
        self.x=torch.arange(N,device=device,dtype=torch.float32)[None,:,None]-N//2
        self.z=torch.arange(M,device=device,dtype=torch.float32)[None,None,:]
        self.bands=S.signal(device)[:,::2].contiguous()
        self.offset=torch.arange(4,0,-1,device=device)
        self.kernel=S.kernel(device)
        self.u=torch.zeros(batch,N,M,device=device)
        self.past=torch.zeros_like(self.u)
        self.wall=torch.zeros(batch,1,1,device=device)
        self.v2=torch.zeros_like(self.u)
        border=torch.minimum(N//2-1.-self.x.abs(),M-1.-self.z)
        self.damp=(-.128*(1.-border/23.).clamp_min(0.).square()).exp().contiguous()
        self.dx=stencil(N,device,False)
        self.dz=stencil(M,device,True).T.contiguous()
        self.go=self.trace()

    def draw(self,lo=0.,hi=1.):
        return lo+(hi-lo)*torch.rand(self.n,1,1,device=self.device,generator=self.generator)

    def medium(self):
        u=self.draw
        x,z=self.x,self.z
        base=u(1.42,1.87)
        tilt=u(-.36,.36)
        width=u(0.,36.)
        height=u(0.,61.)
        rough=u()
        slope=x*tilt+width*torch.sin(x*u(.018,.068)+u(-math.pi,math.pi))
        depth=z-height+slope
        field=base+u(.0015,.015)*depth.clamp_min(0.)
        for k in range(6):
            fold=torch.sin(x*u(.013,.14)+u(-math.pi,math.pi))*u(0.,9.)
            layer=(depth+fold-u(12.,23.)*k)/u(.38,3.6)
            delta=u(-.34,.63)*(.24+rough)
            field=field+delta*torch.sigmoid(layer)
        r=((x-u(-55.,55.))/u(10.,65.)).square()+((z-u(38.,107.))/u(9.,31.)).square()
        field=field+u(-.48,.73)*(.8-r).mul(6.).sigmoid()
        unit=u()
        field=torch.where(unit<.14,base+u(0.,.007)*z,field)
        field=torch.where(unit>.79,field+u(.18,1.18),field)
        self.v2.copy_((.10*field.clamp(1.37,5.08)).square())

    def reference(self):
        x=self.u
        # Eighth-order stencil, antisymmetric upper boundary.
        fn=torch.nn.functional.conv2d
        ghost=torch.cat((-x.index_select(2,self.offset),x,x[:,:,:4]*0.),2)
        a=fn(ghost[:,None],self.kernel[None,None,None])
        b=fn(x[:,None],self.kernel[None,None,:,None],padding=(4,0))
        v=(2.*x-self.past+self.v2*(a+b)[:,0])*self.damp
        v[:,:,0]=0.
        v[:,N//2,1]+=self.wall[:,0,0]
        self.past.copy_(x)
        x.copy_(v)

    def step(self):
        x=self.u
        lap=self.dx@x+x@self.dz
        v=(2.*x-self.past+self.v2*lap)*self.damp
        v[:,:,0]=0.
        v[:,N//2,1]+=self.wall[:,0,0]
        self.past.copy_(x)
        x.copy_(v)

    def trace(self):
        if self.u.device.type!="cuda":
            return self.step
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(4):self.step()
        torch.cuda.current_stream().wait_stream(s)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=s):self.step()
        return g.replay

    def read(self,mode):
        self.medium()
        u=self.draw
        n=self.n
        self.past.zero_()
        self.u.zero_()
        band=(5*u()).long().flatten()
        base=self.bands.index_select(0,band)
        # Vary the shot location relative to the tile. The aperture
        # also acts as a different anti-aliasing filter across widths.
        shift=(u(-1.,1.)*(u()<.61)).flatten()
        step=21
        origin=336
        lag=(u(-22.,22.)*(u()<.45)).round().long().flatten()
        group=torch.arange(n,device=self.device)
        cols=[N//2-w//2+torch.round(shift*w*.415).long()[:,None]+
              torch.arange(w,device=self.device)[None] for w in (60,100)]
        assert cols[1].max()<N and cols[1].min()>=0
        times=torch.arange(0,origin+step*8+1,device=self.device)[None]
        inp=(times-lag[:,None]).clamp(0,base.size(1)-1)
        pulse=base.gather(1,inp)*(times>=lag[:,None])
        frames=[]
        for i,s in enumerate(pulse.unbind(1)):
            self.wall[:,0,0].copy_(s)
            self.go()
            if i<origin or (i-origin)%step:continue
            parts=[]
            for w,ix in zip((60,100),cols):
                a=self.u[group[:,None],ix,72-w//2:72+w//2]
                parts.append(a.reshape(n,20,w//20,20,w//20).mean((2,4)))
            frames.append(torch.stack(parts,1))
        # Reduce without using hidden values for normalization.
        q=torch.stack(frames,2)
        data=torch.stack((q[:,:,:7],q[:,:,2:]),2).flatten(1,2)
        i,j,t=torch.as_tensor(I.sites()[I.arrays()[mode]],device=self.device).long().T
        x=data[:,:,4+t,i,j]
        y=torch.diff(data[:,:,2:,8:12,5:15],dim=2).flatten(2)
        a=x.std(2).mean(1,keepdim=True)[:,:,None]
        scale=u(.014,.065)/a.clamp_min(1.e-6)
        sign=torch.where(u()>.095,1.,-1.)
        row=torch.cat((x,y),2)*sign*scale
        # Bound extreme source cases with tiny pre-arrivals. This cap
        # applies only to simulated study fields, never to predictions.
        row=row*(5./row.abs().amax((1,2),keepdim=True).clamp_min(.001)).clamp_max(1.)
        assert row.shape==(n,4,235) and torch.isfinite(row).all()
        return row,band


@torch.no_grad()
def generate(mode,n,device,seed,batch=128):
    assert n%batch==0
    with curriculum.exact():
        sim=Scatter(batch,device,seed)
        out=[sim.read(mode)[0] for j in range(n//batch)]
    return torch.cat(out,0)
