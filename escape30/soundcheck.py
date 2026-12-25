"""Independent development test. Scalar wave equation in variable media.

Check a path approximation using finite differences rather than samples
from its own predictive distribution. No official velocities, wavefields,
random seeds, shot coordinates or file metadata are used. Development
scores on this generator are exploratory. This is not the provider's
simulation or the final benchmark.
"""
import math
import torch
import numpy as np
from torch import nn
from continuum25 import intake as I


def signal(device):
    from scipy.signal import butter,sosfiltfilt
    bands=np.array([6.,8.5,12.,17.5,25.])
    f=.5*(3.+bands)
    waves=[]
    for k,b in zip(f,bands):
        t=np.arange(1250)*.001-1./k
        u=(np.pi*k*t)**2
        v=(1.-2.*u)*np.exp(-u)
        sos=butter(4,[3.,b],fs=1000.,btype="bandpass",output="sos")
        wave=sosfiltfilt(sos,v)
        waves.append(wave*math.sqrt((b-3.)/24.))
    return torch.as_tensor(np.stack(waves),device=device,dtype=torch.float32)


def profiles(n,N,M,rng):
    from scipy.ndimage import gaussian_filter
    rows=[]
    x=np.arange(N)[:,None]
    z=np.arange(M)[None]
    for i in range(n):
        base=1.48+rng.uniform(0.,.25)
        medium=np.ones((N,M))*base
        height=rng.uniform(0.,90.)
        grad=rng.uniform(.0016,.0055)
        phase=rng.uniform(-np.pi,np.pi)
        slope=rng.uniform(-.24,.24)
        h=z-height+np.sin(.021*x+phase)*rng.uniform(2.,18.)+slope*(x-N*.5)
        medium+=grad*np.maximum(h,0.)
        for k in range(7):
            per=rng.uniform(.011,.055)
            bump=np.sin(per*x+phase*(k+1))*rng.uniform(.1,11.)
            medium+=rng.uniform(-.27,.44)*(h+bump>k*rng.uniform(12.,36.))
        if i%3==0:medium=base+.65*grad*z+np.zeros((N,1))
        if i%3==1:medium+=.22*np.tanh((x-140)/19.)
        rows.append(gaussian_filter(np.clip(medium,1.42,4.5),rng.uniform(.65,4.)))
    return np.asarray(rows,dtype="f4")


def kernel(device):
    c=torch.tensor([-1./560.,8./315.,-.2,1.6,-205./72.,1.6,-.2,8./315.,-1./560.],
                   device=device,dtype=torch.float32)
    return c


def evolve(v,w,ox,device):
    # 1 ms, grid spacing 10 m. Absorb near side and bottom boundaries.
    # Pressure zero at z=0. Odd reflection for the four-cell stencil.
    batch,N,M=v.shape
    v2=(v*.1).square().contiguous()
    s=torch.arange(N,device=device)[:,None]
    z=torch.arange(M,device=device)[None]
    level=torch.minimum(torch.minimum(s,N-1-s),M-1-z)
    damp=torch.exp(-.075*(1.-level/47.).clamp_min(0.).square())
    history=torch.zeros((batch,N,M),device=device)
    old=torch.zeros_like(history)
    source=torch.zeros_like(history)
    source[torch.arange(batch),ox,1]=1.
    a=kernel(device)
    span=torch.arange(4,0,-1,device=device)
    def advance():
        # Buffer is reused between chunks. The static trace never pools
        # samples. Use the scalar pressure, not half-step velocity.
        x=history
        ghost=torch.cat((-x.index_select(2,span),x,torch.zeros_like(x[:,:,:4])),2)
        vertical=nn.functional.conv2d(ghost[:,None],a[None,None,None])
        horiz=nn.functional.conv2d(x[:,None],a[None,None,:,None],padding=(4,0))
        update=(2.*x-old+v2*(horiz+vertical)[:,0]+pulse*source)*damp
        update[:,:,0]=0.
        old.copy_(x)
        x.copy_(update)
    pulse=torch.zeros((batch,1,1),device=device)
    if v.device.type=="cuda":
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):advance()
        torch.cuda.current_stream().wait_stream(s)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=s):advance()
        step=g.replay
    else:step=advance
    # Return both observation clocks, never mix them in a single row.
    history.zero_()
    old.zero_()
    states=[]
    for i in range(1009):
        pulse.copy_(w[:,i,None,None])
        step()
        if i>=672 and (i-672)%42==0:
            states.append(history.clone())
    return torch.stack(states,1)


def design(mode,n,seed,device="cuda"):
    assert n%5==0
    N,M=368,304
    rng=np.random.default_rng(seed)
    v=torch.as_tensor(profiles(n,N,M,rng),device=device)
    label=rng.permutation(n)%5
    wave=signal(device)[label]
    src=N//2+rng.integers(-35,36,n)
    tr=evolve(v,wave,torch.as_tensor(src,device=device),device)
    assert torch.isfinite(tr).all() and tr.shape==(n,9,N,M)
    i,j,t=torch.as_tensor(I.sites()[I.arrays()[mode]],device=device).long().T
    def view(width):
        d=rng.random(n)<.37
        shift=rng.integers(-width//3,width//3+1,n)*d
        left=(src-width//2+shift).clip(8,N-8-width)
        cols=torch.as_tensor(left,device=device)[:,None]+torch.arange(width,device=device)[None]
        box=tr[torch.arange(n,device=device)[:,None],:,cols,144-width//2:144+width//2].transpose(1,2)
        h=width//20
        a=box.reshape(n,9,20,h,20,h).mean((3,5))
        frames=torch.stack([a[:,r:r+7] for r in (0,2)],1).flatten(0,1)
        x=frames[:,4+t,i,j]
        y=torch.diff(frames[:,2:,8:12,5:15],dim=1).flatten(1)
        return torch.cat((x,y),1)
    return torch.cat((view(120),view(200))),np.tile(np.repeat(label,2),2)


if __name__=="__main__":
    import sys
    from pathlib import Path
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    vals=[]
    for seed in range(573311,573319):
        data,k=design("Thermal1Now",30,seed)
        vals.append((data.cpu().numpy(),k))
        print(seed,float(data.abs().max()),float(data.square().mean().sqrt()),flush=True)
    q,s=map(np.concatenate,zip(*vals))
    with Path(sys.argv[1]).open("xb")as fp:np.savez(fp,q=q,k=s)
