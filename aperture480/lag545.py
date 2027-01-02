"""Recover a residual transfer after the first full-history image update.

A lag-domain tap model predicts the cross-spectrum of an observation and
its first proposal. Training can charge the resulting instrument for the
residual it explains when the proposal is replaced by the training target.
The target has no route to the predicted transfer or reconstruction.
"""
import math
import torch
from torch import nn
from feedback528 import Feedback,core_features
from transfer542 import asvector,aswave,factory as build,read as old_read
from fit522 import fit,NF,run
from structure514 import objectives

LAGS=('lag','lag-scramble','lag-prior','lag-free','lag-aux','lag-delay','lag-frozen')
NT=2030

def power(z):return z.real.square()+z.imag.square()

def scalar_shift(a,omega):
    return torch.polar(torch.ones_like(a*omega),-a*omega)

class Align(nn.Module):
    """Windowed, soft correlation peak and signed real impulse correction.

    A short real Fourier basis replaces the padded FFT. The two directions
    use the same frequencies, including in the permutation control. Leave
    the DC bin fixed. The lag range is in samples of the original record.
    """
    def __init__(self,n,shuffled=False,length=24):
        super().__init__()
        assert n>=8 and n<=(NT+1)//2
        u=torch.arange(n)
        if shuffled:
            order=torch.randperm(n-1,generator=torch.Generator().manual_seed(71537))
            u=torch.cat((u[:1],order+1))
        w=u.double()*(2*math.pi/NT)
        lag=torch.arange(-length,length+1).double()
        phase=w[:,None]*lag[None,:]
        taper=torch.cos(.5*math.pi*(u.double()/n).square())
        for key,v in [('w',w),('t',lag),('cs',phase.cos()),('sn',phase.sin()),('window',taper)]:
            self.register_buffer(key,v.float(),persistent=False)
        self.net=nn.Sequential(nn.Conv2d(6,20,(3,7),padding=(1,3)),nn.SiLU(),
                        nn.Conv2d(20,16,(3,5),padding=(1,2)),nn.SiLU(),
                        nn.Conv2d(16,2,(1,3),padding=(0,1)))
        with torch.no_grad():
            self.net[-1].weight.mul_(.01)
            self.net[-1].bias.zero_()
        self.amount=nn.Parameter(torch.tensor(-.12))

    def lag(self,y,z):
        den=power(z)
        smooth=.045*den.mean(-1,keepdim=True)+1.e-6
        v=y*z.conj()*self.window/(den+smooth)
        mass=(self.window*den/(den+smooth)).sum(-1,keepdim=True).clamp_min(1.)
        return (v.real@self.cs-v.imag@self.sn)/mass

    def peak(self,v):
        # A learned amount prevents a weak peak in a nearly unchanged
        # signal from forcing a full demodulation. Positive correlation,
        # not its absolute value, matches the prompt-pulse convention.
        probs=(13.*v-0.5*(self.t/7.).square()).softmax(-1)
        return (probs*self.t).sum(-1,keepdim=True)

    def forward(self,y,z,mode):
        cross=self.lag(y,z)
        base=self.lag(z,z)
        delay=self.peak(cross)
        first=scalar_shift(delay,self.w)
        aligned=self.lag(y*first.conj(),z)
        # Relative echo, initial evidence and source autocorrelation.
        train=torch.stack([cross-base,base,aligned-base,cross,
                (delay/6.).expand_as(cross),(self.t/24.).expand_as(cross)],1)
        u,v=self.net(train.clamp(-4.,4.)).unbind(1)
        gate=(self.amount+v.mean(-1,keepdim=True)).sigmoid()
        t=gate*delay
        taps=.13*u.tanh()
        taps=taps/(1.+taps.abs().sum(-1,keepdim=True)/.44)
        if mode=='lag-delay':taps=taps*0.
        filt=torch.complex(taps@self.cs.T,-taps@self.sn.T)
        return scalar_shift(t,self.w)*(1.+filt),taps,t

def adjust(y,H):
    # Shrink the change toward identity. If H=1 this is exactly y.
    return (y*H.conj()+.02*y)/(power(H)+.02)

def report(H,taps,truth,y):
    err=power(H*truth-y).sum((1,2))
    den=power(y).sum((1,2)).clamp_min(1.e-7)
    return (err/den).mean()+.001*taps.abs().sum(2).mean()

class Lag(Feedback):
    def __init__(self,op,arm,scale,width=40,steps=2):
        assert arm in LAGS and steps==2
        super().__init__(op,'full-lpd',scale,width,steps)
        self.variant=arm
        self.instrument=Align(op.A.size(0)//64,arm=='lag-scramble')

    def compute(self,h,features,y,target=None):
        mode=self.variant
        anchor,_,core,aux=core_features(h,features)
        B=len(h)
        z=anchor
        state=h.new_zeros(B,4,256,256)
        scale=self.scale
        dual=y.new_zeros(B,8,32,y.shape[1]//64)
        prev=torch.zeros_like(y)
        static=torch.cat([core,self.coord.expand(B,-1,-1,-1),
                          aux[:,:,None,None].expand(-1,-1,256,256)],1)
        bias=self.op.bias*self.op.w
        Y=aswave((y+bias)/scale)
        reg=0.
        for k in range(2):
            obs=z.flatten(1)@self.op.A.T
            if k==0:
                signal=obs
                side=(z-h[:,12])*10.
            else:
                Z=aswave((obs+bias)/scale)
                H,taps,dt=self.instrument(Y,Z,mode)
                if target is not None:
                    # Compute a noisy teacher from A and pressure. This is
                    # not the unknown clean trace of the original simulator.
                    truth=aswave((target.flatten(1)@self.op.A.T+bias)/scale)
                    fit_signal=report(H,taps,truth,Y)
                    stage=(z-target).flatten(1).norm(dim=1)/target.flatten(1).norm(dim=1).clamp_min(2.56)
                    reg=.17*stage.mean()
                    if mode not in ('lag-free','lag-prior'):reg=reg+.16*fit_signal
                if mode in ('lag-aux','lag-prior'):H=H*0.+1.
                if mode=='lag-frozen':H=H.detach()
                signal=asvector(H*Z)*scale-bias
                # Difference of signed inverses in the same coordinate system.
                right=asvector(adjust(Y,H)-Y)*scale
                side=(z-h[:,12])*10.+(right@self.op.P).view_as(z)*16.
            diff=(y-signal)/scale
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
                correction=self.dual[k](y/scale,signal/scale,diff,prev,dual)
            dual=(dual+correction).clamp(-8.,8.)
            prev=diff
            adj=y-signal+scale*dual[:,:2].permute(0,2,3,1).reshape(B,-1)
            if k==1:adj=asvector(H.conj()*aswave(adj))
            back=(adj@self.op.A).view_as(z)*4.
            step=torch.stack((z*5.,(z-anchor)*14.,back,side),1)
            design=torch.cat((static,state,step),1).clamp(-10.,10.)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
                u=self.encoding[k](design.contiguous(memory_format=torch.channels_last))
            state=(state+u[:,1:5]).clamp(-6.,6.)
            p=z+.12*u[:,0]
            z=p.clamp(-.15,1.15)+.025*(p-p.clamp(-.15,1.15))
        return (z,u[:,5].clamp(-7.,5.),u[:,6].clamp(-7.,5.)),reg

def factory(home,task,arm,width,depth,scale):
    if arm not in LAGS:return build(home,task,arm,width,depth,scale)
    with torch.no_grad():op=fit(home,task,NF,.04,0)[0]
    net=Lag(op,arm,scale,width,depth).cuda()
    for m in net.modules():
        if isinstance(m,nn.Conv2d):m.to(memory_format=torch.channels_last)
    return net

def read(path,kind,arm,scale=None):
    return old_read(path,kind,'full-lpd' if arm in LAGS else arm,scale)

if __name__=='__main__':
    import sys
    from pathlib import Path
    root,slot=Path(sys.argv[1]),int(sys.argv[2])
    options=sys.argv[3].split(',')
    assert len(options)==4
    run(root,slot,options[slot%4],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),
        width=40,depth=2,lr=.00045,coefficient=1.,loader=read,factory=factory)
