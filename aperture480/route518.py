"""Cluster-only paired development of record-dependent calibration policies."""
from pathlib import Path
import sys,json,time
import torch
import numpy as np
from profiles512 import REGIMES,SALT,sample,disparity
from controller518 import records
from controller518 import train_gate,routing_features,responses,shape_features
from guard517 import Shape,avg
from profile_calibration import spectra
from stage import sha,put
from banks513 import NF,setting
from local517 import resolve
from spectral import tick

def dataset(home,task,split):
    assert split in ('train','val')
    orig=spectra(home,NF,task,split).contiguous()
    return orig

def pack(arr,raw,model):
    # Limit peak allocations by processing independent blocks.
    features=[]
    for ids in torch.arange(len(raw),device=raw.device).split(256):
        q={k:a[ids]for k,a in arr.items()}
        z=raw[ids]
        features.append(routing_features(model,z,q))
    return torch.cat(features)

def clean_error(raw,src,arr):
    err=[]
    for ids in torch.arange(len(raw),device=raw.device).split(256):
        q=arr['est'][ids]
        err.append(torch.stack([disparity(a,src[ids])for a in responses(raw[ids],q)],1))
    return torch.cat(err)

def shape_score(src,x):
    # Fixed low-frequency cosine coefficients. Compute their covariance on source only.
    mu=src.mean(0,keepdim=True)
    z=src-mu
    cov=z.double().T@z.double()/len(z)
    cov.diagonal().add_(.001)
    a=torch.cholesky_inverse(torch.linalg.cholesky(cov)).float()
    b=x-mu
    return ((b@a)*b).sum(1)

def train_data(src,path,shape):
    train=records(path/'training',len(src),src.device)
    idx=torch.arange(len(src),device=src.device)
    raw=sample(src,idx,'training',SALT['train'])
    score=clean_error(raw,src,train)
    features=pack(train,raw,shape)
    # A second source task learns instrument mismatch from a broad class of
    # smooth causal filters. No validation waveform or injection values enter.
    return features,score

def broad(src,seed):
    gen=torch.Generator(device=src.device).manual_seed(seed)
    b,c,n=src.shape
    # Random angle modulations with distributed causal impulse response.
    filt=torch.randn(b,1,26,generator=gen,device=src.device)
    filt=filt+.35*torch.randn(b,c,26,generator=gen,device=src.device)
    filt=filt/filt.norm(dim=2,keepdim=True).clamp_min(.01)
    u=(.06+torch.rand(b,1,1,device=src.device,generator=gen)*.26)
    f=torch.fft.rfft(torch.nn.functional.pad(filt,(3,0)),n=2030)[:,:,:n]
    return src*((1.-u)+u*f)

def shape_train(src):
    # Random filters, unlike a single fixed replica, have no fixed tap.
    a=[]
    b=[]
    for i,x in enumerate(src.split(384)):
        a.append(shape_features(x))
        b.append(shape_features(broad(x,16211+i)))
    a,b=torch.cat(a),torch.cat(b)
    target=a.new_zeros(len(src)*2,2)
    target[:len(a),1]=.12
    target[len(a):,0]=.12
    return torch.cat((a,b)),target

def weight(net,x,temp):
    return (-net(x)/temp).softmax(1)

def run(folder,task):
    setting()
    assert torch.cuda.is_available(), 'CUDA perturbation draws must match the feature cache'
    t0=tick()
    home=folder.parent
    path=resolve(home,task,'basis')
    src=dataset(home,task,'train')
    obs=dataset(home,task,'val')
    model=Shape(src[:10000])
    x,cost=train_data(src,path,model)
    print('training',task,x.shape,cost.mean(0).tolist(),tick()-t0,flush=True)
    router=train_gate(x,cost,objective='regress')
    choice=train_gate(x,cost,objective='choice')
    shape,target=shape_train(src)
    detect=train_gate(shape,target,seed=31769,objective='choice')
    pool=shape[:len(src)]
    q=shape_score(pool[:10000],pool[10000:]).quantile(.99)
    print('trained',task,float(q),tick()-t0,flush=True)
    report=[]
    with torch.no_grad():
        ids=torch.arange(len(obs),device=src.device)
        for name in REGIMES:
            arr=records(path/name,len(obs),src.device)
            y=sample(obs,ids,name,SALT['val'])
            z=pack(arr,y,model)
            a=shape_features(y)
            flag=weight(detect,a,1.)[:,1]
            high=shape_score(pool[:10000],a)>q
            one=torch.zeros_like(arr['weights'])
            one[:,0]=1.
            results={'identity':one,'profile':arr['weights'],'regress':weight(router,z,.22),
                     'choice':weight(choice,z,1.)}
            r=results['regress']
            results['shape']=torch.where(high[:,None],one,r)
            results['filter']=(1.-flag[:,None])*r+flag[:,None]*one
            vals={}
            for tag,w in results.items():
                u=avg(y,arr['est'],w)
                vals[tag]=float(disparity(u,obs).mean())
            er=clean_error(y,obs,arr)
            vals['oracle']=float(er.amin(1).mean())
            report.append(dict(task=task,kind=name,loss=vals,reject=float(high.float().mean()),
                               learned=float(flag.mean()),regression=r.mean(0).tolist()))
            print('val',name,round(float(high.float().mean()),3),round(float(flag.mean()),3),
                 [(k,round(v,5))for k,v in vals.items()],flush=True)
    put(folder/(task+'.json'),dict(task=task,seconds=tick()-t0,rows=report))
    print('done',task,round(tick()-t0,3),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
