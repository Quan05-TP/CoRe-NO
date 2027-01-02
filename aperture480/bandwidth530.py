"""A paired spectral aperture diagnostic on train/validation only.

Use all 2,030 samples of all 32 retained receiver histories. The calibration
is a training fit. High frequencies are supplied by extra adjoint maps at
the same spatial resolution as the original inversions. Do not extrapolate
a correction beyond its trained band without reporting that approximation.
"""
from pathlib import Path
import json,sys,os
import torch
import numpy as np
from profile_calibration import spectra
from stage import put,sha
from spectral import tick,extract,load_angles,spec,real
from phase import kernel,mapmatrix
from banks513 import NF,setting,REGIMES,SIZES
from project521 import expand
from profiles512 import sample,SALT
from local517 import transfer,location

LIMITS=(320,480,704,1016)

def power(y):
    z=y.abs().square().double().sum((0,1))
    # Nyquist and DC appear only once in a real signal.
    z[1:-1]*=2.
    return [float(z[:k].sum()/z.sum())for k in LIMITS]

def transforms(home,task):
    path=home/'preview'/task
    x=extract(path,'pressure',2304)
    y=extract(path,'signal',2304)
    theta=load_angles(home,task,x,y)
    n=LIMITS[-1]
    Y=spec(y,n)
    a=x.flatten(1)
    rows=[]
    for i in range(32):
        h=kernel(theta[i],a[:1536],Y[:1536,i],n,6,.0005)
        m=mapmatrix(theta[i],h)[:,NF:]
        rows.append(torch.view_as_real(m).permute(1,2,0).reshape(-1,len(m)).contiguous())
    H=torch.cat(rows)
    del rows
    # Reorder frequency blocks for per-band backprojections.
    d=H.view(32,n-NF,2,-1)
    ops=[]
    for lo,hi in zip(LIMITS[:-1],LIMITS[1:]):
        M=d[:,lo-NF:hi-NF].contiguous().flatten(0,2)
        b=real(Y[1536:2048,:,lo:hi])-a[1536:2048]@M.T
        bias=b.mean(0)
        g=real(Y[2048:,:,lo:hi])
        err=g-a[2048:]@M.T-bias
        v=(g-bias)@M
        s=v.square().mean().sqrt().clamp_min(1.e-9)
        print('band',task,lo,hi,float(err.norm()/g.norm()),float(s),flush=True)
        ops.append((M,bias,s))
    return ops

def high(y,ops):
    result=[]
    for (M,bias,scale),lo,hi in zip(ops,LIMITS[:-1],LIMITS[1:]):
        obs=real(y[:,:,lo:hi])
        v=((obs-bias)@M)/scale
        result.append(v.view(len(y),256,256))
    return torch.stack(result,1)

@torch.no_grad()
def run(root,slot):
    task='sv'if slot<4 else 'sm'
    j=slot%4
    home=root.parent
    setting()
    t=tick()
    matrices=transforms(home,task)
    print('built',task,slot,tick()-t,flush=True)
    info=[]
    for split in ('train','val'):
        n=SIZES[split]
        x=spectra(home,LIMITS[-1],task,split).contiguous()
        assert x.shape==(n,32,LIMITS[-1])
        idx=torch.arange(j,n,4,device=x.device)
        if split=='train':print('training power',task,power(x),flush=True)
        for kind in (('expanded',) if split=='train' else REGIMES):
            path=location(home)/root.name/task/kind/str(j)
            path.mkdir(parents=True,exist_ok=True)
            if (path/'done.json').exists():
                assert transfer((path,root/task/kind/str(j)))
                info.append(json.loads((path/'done.json').read_bytes()))
                continue
            # Build the wider wave by changing the length only. Verify low bins.
            tm=tick()
            if split=='train':
                # Cap allocations by building perturbations on intact input.
                y=expand(x)[j::4].contiguous()
                ref=expand(x[:,:,:NF].contiguous())[j::4].contiguous()
            else:
                y=sample(x[idx],idx,kind,SALT[split])
                ref=sample(x[idx,:,:NF],idx,kind,SALT[split])
            err=float((y[:,:,:NF]-ref).norm()/ref.norm())
            assert err<.00001
            # Enforce a real Nyquist coefficient for a temporal interpretation.
            y[:,:,-1]=y[:,:,-1].real.clone()
            start=tick()
            a=torch.cat([high(z,matrices)for z in y.split(128)])
            elapsed=tick()-start
            assert a.abs().max()<65500.
            with (path/'wide.npy').open('wb')as f:np.save(f,a.half().cpu().numpy(),allow_pickle=False)
            state=dict(task=task,split=split,kind=kind,shard=j,rows=len(y),compute=elapsed,initial=err,
                       hashes={'wide.npy':sha(path/'wide.npy')},elapsed=tick()-tm)
            put(path/'done.json',state)
            assert transfer((path,root/task/kind/str(j)))
            print('sealed',task,slot,kind,len(y),elapsed,tick()-t,flush=True)
            info.append(state)
            del y,ref,a
        del x
    put(root/f'slot{slot}.json',dict(task=task,slot=slot,rows=info,elapsed=tick()-t))
    print('complete',task,slot,round(tick()-t,3),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
