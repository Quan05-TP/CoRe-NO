"""Hypotheses about transport. Generated training and calibration pairs.

No records are drawn from the reserved systems. Two broad classes of
new conditional ambiguity are mixed into a smaller fraction of the
H25 bank. Each branch is varied in parameters, orientation and units.
The same generative priors are given to all contemporary competitors.
"""
import math
import torch
from inverse29 import generators as G


class Transport(G.Draw):
    def choice(self,n,values):
        grid=self.x.new_tensor(values)
        return grid[(self.unit(n)*len(values)).long()]

    def jitter(self,n,lo,hi):
        return self.span(n,math.log(lo),math.log(hi)).exp()

    def shot(self,n):
        # Aperture, speed and wavelet are unknown. Narrow and broad
        # components of the emitted waveform traverse the same warped
        # distance. Mix reflections and small incoherent components.
        x,y,t=self.x,self.y,self.t
        lateral=self.sign(n)*x
        upright=self.unit(n)<.83
        a=torch.where(upright,lateral,y*self.sign(n))
        b=torch.where(upright,y,x)*torch.where(self.unit(n)<.91,1.,-1.)
        depth=torch.where(self.unit(n)<.74,self.choice(n,[14.4,24.]),self.span(n,11.,33.))
        offset=torch.where(self.unit(n)<.37,self.span(n,-9.6,9.6),.5*self.normal(n))
        v0=self.span(n,1.48,2.93)
        speed=(v0*depth*(.042/1.44))
        grad=self.span(n,-.22,.36)
        # Ratio of local to average velocity is higher with depth.
        ss=speed*(1.+self.steps*self.span(n,.018,.124))
        r0=torch.sqrt(depth.square()+offset.square())
        radius=torch.sqrt((a-offset).square()+(b+depth).square())
        delay=(radius-r0)/(ss*(1.+grad*(1.+b/depth)))
        timing=self.span(n,14.5,24.5)
        peak=torch.where(self.unit(n)<.74,
                         self.choice(n,[4.5,5.75,7.5,10.25,14.]),self.span(n,3.,14.5))
        omega=peak*.042*(2.*math.pi)
        omega=omega*(1.+self.span(n,.034,.16)*self.types)
        arrival=r0/ss+2.*math.pi/omega-timing
        arrival=torch.where(self.unit(n)<.2,self.span(n,-5.,5.),arrival)
        slow=self.jitter(n,.008,1.)
        phase=delay+arrival-t+slow*(self.normal(n)*.05*a+self.normal(n)*.009*a*b)
        phase+=.15*slow*torch.sin(a*self.span(n,.18,.6)+b*self.span(n,.1,.42))
        # Modulate amplitude by dipole orientation, geometric spreading
        # and finite spatial averaging. The two paths are not in phase.
        decay=(r0/radius.clamp_min(1.)).pow(self.span(n,.4,1.43))
        decay*=((b+depth)/radius).clamp(.1,1.)
        width=self.span(n,.23,.56)
        phi=self.span(n,-1.9,1.9)
        phase_shift=self.span(n,-.7,.7)
        def pulse(z):
            u=z*omega
            return (torch.cos(u+phi)+.21*torch.sin(u*1.4+phase_shift))*torch.exp(-.5*(u*width).square())
        def reflection(h):
            return pulse(phase+h*slow*self.normal(n)*a*.083-self.span(n,1.,10.)+
                         b*self.normal(n)*.25)
        primary=pulse(phase)
        secondary=self.normal(n)*.18*reflection(1.)+self.normal(n)*.085*reflection(2.)
        scatter=0.
        for i in range(4):
            w=omega*self.span(n,.65,1.4)
            theta=self.span(n,-math.pi,math.pi)
            tr=t+(a*torch.sin(theta)+b*torch.cos(theta))/ss
            scatter=scatter+self.normal(n)*torch.cos(w*tr+self.span(n,-math.pi,math.pi))
        # An attenuated moving background may dominate a late shot.
        value=decay*(primary+secondary)+scatter*self.jitter(n,.001,.053)
        value*=self.sign(n)*self.jitter(n,.025,.17)
        return self.observe(value,1.,0.,self.jitter(n,1.e-6,.0025))

    def column(self,n):
        # Buoyant translation in a stratified background. An axis
        # changes direction under reflection but the temporal arrow
        # does not. The cap spreads as the material approaches a plate.
        x,y=self.x,self.y
        flip=self.sign(n)
        y=y*flip
        vertical=(self.unit(n)<.88)
        a,b=torch.where(vertical,x,y),torch.where(vertical,y,x)
        age=self.span(n,-6.5,9.)
        step=self.jitter(n,.001,.78)
        dy=step*(1.+self.steps*self.span(n,.035,.27))
        dh=dy*self.t
        ambient=self.normal(n)*.12
        peak=self.span(n,3.35,6.65)
        spread=(self.span(n,.15,.5)*(age+dh-1.2)).sigmoid()
        # The profile contains a stagnant layer, a nearly constant core
        # and a weak basal gradient. Neither gradient nor direction
        # need be recoverable from temporal derivatives alone.
        thick=self.span(n,2.6,7.9)
        static=self.span(n,-.17,.17)+.5+ambient
        temp=(10.-b)/thick
        static=static+.64*(temp-.13*torch.nn.functional.softplus((temp-1.)/.13))
        static-=self.span(n,.001,.019)*b
        width=self.span(n,.65,2.65)*(1.+self.types*self.span(n,.035,.135))
        center=self.normal(n)*(self.unit(n)*2.8+.06)+self.normal(n)*.052*(b+4.)+.11*dh*self.normal(n)
        radius=width*(1.+self.span(n,.55,2.7)*spread)
        mid=peak-torch.nn.functional.softplus((peak-age-dh)*1.35)/1.35
        cap=torch.exp(-.5*(((a-center)/radius)**2+((b-mid)/self.span(n,.85,3.5))**2))
        tail=(.5+.5*torch.tanh((mid-b)/1.8))*torch.exp(-.5*((a-center)/(.64*width))**2)
        # Coupled small-scale material lobes with either sign.
        lobe=torch.exp(-.5*(((a-center).abs()-radius)**2/self.span(n,.6,2.5)+
                             ((b-mid+1.7)/self.span(n,.85,2.5))**2))
        amp=self.sign(n)*self.jitter(n,.024,.32)
        anomaly=amp*(cap+self.span(n,.27,.92)*tail+self.normal(n)*.23*lobe)
        drift=amp*self.normal(n)*.032*dh
        drift=drift*(1.+.58*torch.sin(.38*b+.19*a+self.normal(n)))
        tilt=dh*self.span(n,-.12,.12)
        texture=self.normal(n)*.017*torch.cos(a*.61+b*.53-tilt)
        noise=self.jitter(n,.0004,.056)*step
        return self.observe(static+anomaly+drift+texture,self.jitter(n,.46,1.07),
                            self.span(n,-.16,.16),noise)

    def shear(self,n):
        # Translation, stagnation and perturbation near a cellular flow.
        a,b=self.arrange(n)
        x,y=a,b
        speed=self.jitter(n,.006,1.5)
        ratio=(1.+self.steps*self.span(n,.03,.27))
        t=self.t*speed*ratio
        phase=self.span(n,-math.pi,math.pi)
        size=self.choice(n,[1.,1.5,2.,3.,4.])*math.pi/10.
        rad=self.normal(n)
        # Local incompressible circulation with opposite tangential
        # transport on the two sides, plus unresolved modes.
        def flow(a,b):
            u=torch.cos(size*a+phase)*torch.sin(.157*b)
            v=-torch.sin(size*a+phase)*torch.cos(.157*b)*(size/.157)**.48
            return u*rad,v*rad
        u,v=flow(a,b)
        d,e=flow(a-.5*t*u,b-.5*t*v)
        X=a-t*d
        Y=b-t*e
        s=self.types*self.span(n,.015,.13)
        temp=.5-self.span(n,0.,.3)*b/10.
        temp=temp-self.span(n,.003,.072)*(Y-b)
        z=self.span(n,.015,.088)*torch.sin(size*X+phase)*torch.cos(.157*Y)
        for j in range(7):
            scale=self.jitter(n,.19,1.65)
            xx=self.normal(n)*scale
            yy=self.normal(n)*scale
            drift=self.normal(n)*t*.36
            lag=self.span(n,.45,1.82)*(1.+s)
            term=xx*(x+(X-x)*lag)+yy*(y+(Y-y)*lag)+drift
            z=z+self.normal(n)*.04*torch.cos(term+self.span(n,-math.pi,math.pi))/(1.+scale)
        return self.observe(temp+z,self.span(n,.54,1.41),0.,self.jitter(n,.0001,.018)*speed)


@torch.no_grad()
def bank(mode,n,device="cuda",seed=1560793):
    engine=Transport(mode,device,seed)
    z=[]
    for family in (engine.shot,engine.column,engine.shear):
        out=torch.empty(n,4,235,device=device)
        for p in out.split(1024):
            p.copy_(family(len(p)))
        assert torch.isfinite(out).all() and out.abs().max()<20.
        z.append(out)
    return z


def mix(data,mode,n,seed=1560793,quota=8):
    # Three new families, equal numbers. No row or trajectory from any
    # held-out system. All members of a quartet stay together.
    extra=bank(mode,n,data[0].device,seed)
    out=[]
    for k,v in enumerate(data):
        assert len(v)%quota==0
        q=extra[k]
        table=v.clone()
        table[quota-1::quota]=q[torch.arange(len(v)//quota,device=v.device)%len(q)]
        out.append(table)
    return out
