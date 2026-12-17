"""Support-only leave-one-object-out calibration of a frozen neural correction."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from atlas import episodes
from .diagnose import checkpoint,predict


def pack(rows,refs,device):
    norm=episodes.scales(refs)
    ctx=episodes.support(refs)
    b,y,sy=episodes.pack(rows,norm,ctx,device)
    sb,target,hist=episodes.pack(refs,norm,ctx,device)
    sb=episodes.reveal(sb,hist,episodes.uniform(hist))
    b['support']=(sb,target,hist)
    return episodes.reveal(b,sy,episodes.uniform(sy)),y


@torch.inference_mode()
def check(root,run,device):
    row,net,sha=checkpoint(run,device)
    train=episodes.Cases(root,'HX','train')
    val=episodes.Cases(root,'HX','val')
    if {str(r['group']) for r in train}&{str(r['group']) for r in val}:
        raise ValueError('overlapping groups')
    sd=torch.as_tensor(episodes.scales(train)[1],device=device)
    result=dict(checkpoint=sha,seed=129)
    for n in (16,64):
        gen=np.random.default_rng(129)
        refs=episodes.select_support([train[int(i)] for i in gen.permutation(len(train))[:n]],n)
        numerator,denominator=[],[]
        for j in range(n):
            b,y=pack([refs[j]],refs[:j]+refs[j+1:],device)
            P,_,_=predict(net,b,True)
            d=(P['raw']-P['base']).double()
            e=(y-P['base']).double()
            numerator.append((e*d*b['w'][...,None]).sum().item())
            denominator.append((d*d*b['w'][...,None]).sum().item())
        alpha=float(np.clip(sum(numerator)/max(1.e-16,sum(denominator)),0.,1.))
        scores={k:[] for k in ('driver','original','calibrated')}
        for j in range(0,len(val),8):
            b,y=pack([val[i] for i in range(j,min(len(val),j+8))],refs,device)
            P,mix,_=predict(net,b,True)
            for k,a in [('driver',0.),('original',mix),('calibrated',alpha)]:
                est=P['base'].double()+a*(P['raw']-P['base']).double()
                e=(est-y)*b['ystd'][:,None]/sd
                scores[k].extend((e.square().mean(2)*b['w']).sum(1).sqrt().tolist())
        result[n]=dict(alpha=alpha,old=mix,**{k:float(np.mean(t)) for k,t in scores.items()})
        print(n,result[n],flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','run','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    out=check(a.root,a.run,torch.device(a.device))
    with a.out.open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
