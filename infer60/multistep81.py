"""Longer source histories, same dynamics as reach53.simulation.Solver.

Only the length of integration changes. A history and its response always
come from the same simulation. All fields, coefficients and hidden initial
values remain outside the inference programs.
"""
import math,torch
from reach53.simulation import Solver,velocity,diffuse,roll


class Sequence(Solver):
    def __init__(self,seed,n,nt=37,device="cuda"):
        super().__init__(seed,n,128,device)
        self.nt=nt

    def wave(self,gap=6,burn=88,mode=0):
        # Heterogeneous acoustic pressure p_tt = K div(rho^{-1} grad p).
        # Face fluxes use harmonic averaging of inverse density. Global CFL
        # bound from the row sums, including at sharp jumps.
        den=(.24*self.colored(self.random(4.,17.))).exp().clamp(.55,1.8)
        c=self.random(.19,.415)*(.12*self.colored(self.random(4.,21.))).exp()
        p=0.
        for j in range(5):
            r=self.ellipse()
            enabled=(self.random()>.35).float()if j else 1.
            q=(r-self.random(2.,18.))/self.random(.85,4.)
            amp=self.random(.2,1.7)*(self.gaussian().sign()if mode else 1.)
            p=p+enabled*amp*torch.exp(-.5*q.square())
            flag=(self.ellipse()<self.random(3.,18.))&(self.random()<(.82 if mode else .36))
            den=torch.where(flag,self.random(.55,2.3),den)
            c=torch.where(flag,self.random(.12,.51),c)
        if mode==2:
            p=p+.22*self.colored(self.random(.95,5.))
        c=c.clamp(.1,.445)
        K=den*c.square()
        tx=2./(den+roll(den,-1,-2))
        ty=2./(den+roll(den,-1,-1))
        def acc(p):
            fx=tx*(roll(p,-1,-2)-p)
            fy=ty*(roll(p,-1,-1)-p)
            return K*(fx-roll(fx,1,-2)+fy-roll(fy,1,-1))
        visc=self.random(.0003,.018)
        last=p+.5*acc(p)
        frames=[]
        for j in range(burn+((self.nt-1)*gap)+1):
            if j>=burn and (j-burn)%gap==0:
                frames.append(p)
            v=p-last
            p,last=p+v+acc(p)+visc*diffuse(v),p
        return torch.stack(frames,dim=1)

    def tracer(self,gap=8,burn=55,mode=0):
        # Tracer in a slowly evolving divergence-free field. Antidiffusive
        # interpolation with a monotonicity limiter, periodic in both axes.
        psi=self.colored(self.random(3.,15.))
        a=self.random(.8,2.2)
        z=self.colored(self.random(1.,7.))
        p=(a*z).tanh()
        if mode==1:p=1.-(-a*z.square()).exp()
        if mode==2:p=z
        direction=self.random(-math.pi,math.pi)
        u,v=velocity(psi,-1),-velocity(psi,-2)
        amp=(u.square()+v.square()).mean((1,2),True).sqrt().clamp_min(.00001)
        speed=self.random(.3,1.55)
        u0=speed*(u/amp+.45*direction.cos())
        v0=speed*(v/amp+.45*direction.sin())
        damp=self.random(.001,.012)
        period=self.random(.001,.04)
        forcing=self.colored(self.random(1.,5.))*self.random(.0,.007)
        cells=self.side*self.side
        def advect(p,u,v,correction=None):
            x,y=self.x-u,self.y-v
            i,j=x.floor().long(),y.floor().long()
            dx,dy=x-i,y-j
            idx=torch.stack([self.side*(a%self.side)+b%self.side
                             for a,b in ((i,j),(i+1,j),(i,j+1),(i+1,j+1))],1)
            w=p.view(self.n,cells).gather(1,idx.flatten(1)).view_as(idx)
            a,b,c,d=w.unbind(1)
            q=(a+(b-a)*dx)*(1.-dy)+(c+(d-c)*dx)*dy
            if correction is not None:q=(q+correction).clamp(w.amin(1),w.amax(1))
            return q
        frames=[]
        for j in range(burn+((self.nt-1)*gap)+1):
            if j>=burn and (j-burn)%gap==0:
                frames.append(p)
            u,v=u0*(j*period).cos(),v0*(j*period).cos()
            forward=advect(p,u,v)
            back=advect(forward,-u,-v)
            q=advect(p,u,v,.5*(p-back))
            p=q+damp*diffuse(q)+forcing
        return torch.stack(frames,dim=1)

    def active(self,gap=6,burn=48,mode=0):
        # Vorticity and density on the torus, with buoyancy feedback. Each
        # step uses a spatially uniform, trajectory-specific timestep set
        # before sampling the window. Check the CFL envelope on return.
        w=self.colored(self.random(2.,7.))*.14
        theta=(self.colored(self.random(1.25,6.))*self.random(.8,4.)).tanh()
        nu=self.random(.014,.072)
        kappa=self.random(.004,.048)
        buoy=self.random(.001,.012)
        flow=self.random(.08,.4)
        state=torch.fft.rfft2(torch.stack([w,theta],1))*self.mask
        def rhs(z):
            om,t=z.unbind(1)
            psi=self.inv*om
            v1,v2,ox,oy,tx,ty=torch.fft.irfft2(torch.stack([
                self.il*psi,-self.ik*psi,self.ik*om,self.il*om,self.ik*t,self.il*t],1)).unbind(1)
            v1=v1+flow
            x,y=torch.fft.rfft2(torch.stack([v1*ox+v2*oy,v1*tx+v2*ty],1)).unbind(1)
            rate=torch.stack([buoy*self.ik*t-x-nu*self.k2*om,
                              -y-kappa*self.k2*t],1)*self.mask
            return rate,(v1.abs()+v2.abs()).amax((1,2),True)
        frames=[]
        _,u0=rhs(state)
        step=.32/(u0[:,None]+1.3)
        peak=torch.zeros_like(u0)
        for j in range(burn+((self.nt-1)*gap)+1):
            if j>=burn and (j-burn)%gap==0:
                frames.append(torch.fft.irfft2(state[:,1]))
            k1,m=rhs(state)
            peak=torch.maximum(peak,m)
            k2,_=rhs(state+step*k1)
            k3,_=rhs(state+.25*step*(k1+k2))
            state=state+step/6.*(k1+k2+4.*k3)
        self.cfl=(peak*step[:,0]).amax()
        if not self.cfl<1.:raise ArithmeticError("tracer CFL")
        return torch.stack(frames,dim=1)
