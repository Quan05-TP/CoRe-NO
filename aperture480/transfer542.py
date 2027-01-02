"""Two receiver-space residuals computed from one corrected history.

The first uses the learned dual discrepancy. The second discounts residuals
with the phase and amplitude patterns of a change in the instrument. In the
crossed version each frequency group estimates a field on the *other* group.
Common image-translation directions can be retained. No test-time optimization.
"""
import math
import numpy as np
import torch
from torch import nn
from feedback528 import Feedback,core_features
from contrasts522 import components,image,cell
from fit522 import fit,NF,run,pack,network

STEER=('tangent','cross','protect','misalign','amplitude','delay-only','free-dual','pooled-protect',
       'convex-pooled','convex-cross','convex-protect','convex-free')

def normals(theta):
    a,r,_=theta.double().unbind(1)
    U=torch.stack((a.cos(),a.sin()),1)*r[:,None]/128.
    assert U.shape==(32,2)and float(torch.linalg.cond(U))<100.
    Q,_=torch.linalg.qr(U,mode='reduced')
    return (Q@Q.T).to(theta.dtype)

def aswave(x):
    return torch.view_as_complex(x.contiguous().view(len(x),32,-1,2))

def asvector(z):
    return torch.view_as_real(z.resolve_conj().contiguous()).flatten(1)

def slope(s,r,omega,mask,damping=.035):
    # Scalar real regression in the (real,imaginary) plane. A real gain
    # and a phase tangent are orthogonal for every single complex sample.
    cross=s.conj()*r
    power=s.real.square()+s.imag.square()
    def stats(u):
        a=(u*mask).sum(-1)
        return torch.stack((a,u.sum(-1)-a),2)
    def ridge(y,d):
        num=stats(y)
        den=stats(d)
        penalty=damping*den.mean(1,keepdim=True)+1.e-6
        return num/(den+penalty),num.sum(2)/(den+penalty).sum(2)
    dg,gain=ridge(cross.real,power)
    dt,delay=ridge(-omega*cross.imag,power*omega.square())
    return dt,dg,delay,gain

def residual(s,r,omega,mask,Q,mode):
    dt,dg,delay,gain=slope(s,r,omega,mask)
    if mode in ('tangent','pooled-protect','convex-pooled'):
        dt,dg=delay[:,:,None],gain[:,:,None]
    else:
        # Predict the field on band zero using only band one and vice versa.
        dt=dt[:,:,1:]*mask+dt[:,:,:1]*(1.-mask)
        dg=dg[:,:,1:]*mask+dg[:,:,:1]*(1.-mask)
    protect=mode in ('protect','convex-protect','misalign','pooled-protect')
    if protect:
        if mode=='misalign':
            # A cyclic shift preserves the first-harmonic space on a circle.
            order=(torch.arange(32,device=Q.device)*11+5)%32
            Q=Q[order][:,order]
        dt=dt-Q@dt
    if mode=='delay-only':dg=dg*0.
    if mode=='amplitude':dt=dt*0.
    dg=dg-dg.mean(1,keepdim=True)
    # Relative corrections only. The tangent formula becomes unreliable
    # far from the current iterate. Bound phase and log-gain corrections.
    t=1.6*torch.tanh(dt/1.6)
    g=.18*torch.tanh(dg/.18)
    # A componentwise cap need not preserve either linear constraint.
    if protect:t=t-Q@t
    g=g-g.mean(1,keepdim=True)
    return r-s*(g-1j*omega*t)

def capacity(mode):
    return mode in ('convex-pooled','convex-cross','convex-protect','convex-free')

class Steering(Feedback):
    def __init__(self,op,arm,scale,theta,width,depth):
        assert arm in STEER
        super().__init__(op,'full-lpd',scale,width,depth)
        self.method=arm
        self.register_buffer('Q',normals(theta).float(),persistent=False)
        k=torch.arange(op.A.size(0)//64)
        self.register_buffer('omega',k.float()*(2*math.pi/2030.),persistent=False)
        self.register_buffer('mask',((k//12)%2==0).float(),persistent=False)

    def compute(self,h,features,y,target=None):
        mode=self.method
        anchor,last,core,aux=core_features(h,features)
        B=len(h)
        z=anchor
        state=h.new_zeros(B,4,256,256)
        scale=self.scale
        dual=y.new_zeros(B,8,32,y.shape[1]//64)
        prev=torch.zeros_like(y)
        static=torch.cat((core,self.coord.expand(B,-1,-1,-1),aux[:,:,None,None].expand(-1,-1,256,256)),1)
        for k in range(self.depth):
            obs=z.flatten(1)@self.op.A.T
            difference=(y-obs)/scale
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
                correction=self.dual[k](y/scale,obs/scale,difference,prev,dual)
            dual=(dual+correction).clamp(-8.,8.)
            prev=difference
            dualvec=lambda j:dual[:,j:j+2].permute(0,2,3,1).reshape(B,-1)
            # Correct in the complex coordinates of the measured waveform,
            # including the offset subtracted by the fitted operator.
            primary=y-obs+scale*dualvec(0)
            if mode in ('free-dual','convex-free'):
                extra=difference
            else:
                signal=aswave((obs+self.op.bias*self.op.w)/scale)
                extra=asvector(residual(signal,aswave(difference),self.omega,self.mask,self.Q,mode))
            extra=scale*(extra+dualvec(2))
            back,other=((torch.cat([primary,extra],0)@self.op.A)*4.).reshape(2,B,256,256).unbind(0)
            step=torch.stack((z*5.,(z-anchor)*14.,back,other),1)
            design=torch.cat((static,state,step),1).clamp(-10.,10.)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
                u=self.encoding[k](design.contiguous(memory_format=torch.channels_last))
            state=(state+u[:,1:5]).clamp(-6.,6.)
            p=z+.12*u[:,0]
            if capacity(mode) and k==0:
                # The probability simplex includes the current image.
                # The reference logit is fixed at zero in each band.
                logits=cell(u[:,7:16]).unflatten(1,(3,3))
                ref=torch.zeros_like(logits[:,:,:1])
                weights=torch.cat((logits,ref),2).softmax(2)[:,:,:3]
                p=p+image(components(last[:,:3]-anchor[:,None]),weights)
            # Avoid flat tails when a step saturates. The final metric still
            # clips physical pressure to [0,1] for every trained algorithm.
            z=p.clamp(-.15,1.15)+.025*(p-p.clamp(-.15,1.15))
        return (z,u[:,5].clamp(-7.,5.),u[:,6].clamp(-7.,5.)),0.

def directions(home,task):
    ids=range(4)if task=='sv'else range(4,8)
    return torch.from_numpy(np.concatenate([np.load(home/'phase'/f'phase{i}.npz')['theta'] for i in ids])).float()

def factory(home,task,arm,width,depth,scale):
    if arm not in STEER:return network(home,task,arm,width,depth,scale)
    with torch.no_grad():op=fit(home,task,NF,.04,0)[0]
    net=Steering(op,arm,scale,directions(home,task),width,depth).cuda()
    for m in net.modules():
        if isinstance(m,nn.Conv2d):m.to(memory_format=torch.channels_last)
    return net

def read(path,kind,arm,scale=None):
    return pack(path,kind,'full-lpd' if arm in STEER else arm,scale)

if __name__=='__main__':
    import sys
    from pathlib import Path
    d,slot=Path(sys.argv[1]),int(sys.argv[2])
    jobs=sys.argv[3].split(',')
    assert len(jobs)==4
    run(d,slot,jobs[slot%4],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),
        width=40,depth=2,lr=float(sys.argv[7]),coefficient=.0,loader=read,factory=factory)
