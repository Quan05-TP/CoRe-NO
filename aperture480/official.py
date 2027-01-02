"""Independent Torch implementation of the OADAT modified U-Net.

Özdemir et al., github.com/firatozdemir/oadat-evaluate/src/architectures.py
at 200b7e905456d642c54d4fac48602b3166cc727a. Loading requires the original
author checkpoint. The conversion fixture is made by conversion.py.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Res(nn.Module):
    def __init__(self,n,c):
        super().__init__()
        self.conv1=nn.Conv2d(n,c,3,padding=1)
        self.BN1=nn.BatchNorm2d(c,eps=.001,momentum=.01)
        self.conv2=nn.Conv2d(c,c,3,padding=1)
        self.BN2=nn.BatchNorm2d(c,eps=.001,momentum=.01)
        self.match=nn.Conv2d(n,c,1)
    def forward(self,x):
        return F.relu(self.BN2(self.conv2(F.relu(self.BN1(self.conv1(x))))+self.match(x)))

def up(t):
    return F.interpolate(t,scale_factor=2,mode='bilinear',align_corners=False)

class Skip(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.Wx=nn.Conv2d(n,n,1,bias=False)
        self.Wg=nn.Conv2d(2*n,n,1)
        self.Phi=nn.Conv2d(n,1,1)
    def forward(self,x,low):
        s=F.relu(self.Wx(F.avg_pool2d(x,2))+self.Wg(low))
        return up(self.Phi(s).sigmoid())*x

class Official(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1=Res(1,32)
        for level in range(1,5):
            n=16*(2**level)
            setattr(self,'c'+str(level+1),Res(n,n*2))
            setattr(self,'AG_'+str(level),Skip(n))
            setattr(self,'dc'+str(level),Res(3*n,n))
        self.preds=nn.Conv2d(32,1,1)
        for mod in self.modules():
            if isinstance(mod,nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight)
                if mod.bias is not None:nn.init.zeros_(mod.bias)
    def forward(self,x):
        t=self.c1(x)
        pyramid=[]
        for j in range(1,5):
            pyramid.append(t)
            t=getattr(self,'c'+str(j+1))(F.max_pool2d(t,2))
        for j in range(4,0,-1):
            skip=getattr(self,'AG_'+str(j))(pyramid[j-1],t)
            t=getattr(self,'dc'+str(j))(torch.cat((skip,up(t)),1))
        return self.preds(t)

@torch.no_grad()
def reference(root,task,device='cpu'):
    m=Official().eval()
    params=m.state_dict()
    with np.load(root/'converted'/(task+'.npz'),allow_pickle=False) as f:
        names=set(f.files)-{'source','expected'}
        for key,param in params.items():
            if key.endswith('.num_batches_tracked'):continue
            *path,kind=key.split('.')
            bn=path[-1].startswith('BN')
            label={'weight':'gamma' if bn else 'kernel','bias':'beta' if bn else 'bias',
                   'running_mean':'moving_mean','running_var':'moving_variance'}[kind]
            src='/'.join(path+[label])
            names.remove(src)
            a=torch.from_numpy(f[src])
            if a.ndim==4:a=a.permute(3,2,0,1)
            assert a.shape==param.shape
            param.copy_(a)
        assert not names
        m.load_state_dict(params,strict=True)
        m.to(device=device,memory_format=torch.channels_last)
        x=torch.from_numpy(f['source']).permute(0,3,1,2).to(device)
        y=torch.from_numpy(f['expected']).permute(0,3,1,2).to(device)
        old=torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32=False
        try:err=(m(x)-y).abs()
        finally:torch.backends.cudnn.allow_tf32=old
        print('parity',task,float(err.max()),float(err.mean()),flush=True)
        assert err.max()<2.e-5 and err.mean()<1.e-6
    return m

if __name__=='__main__':
    torch.set_num_threads(4)
    for key in ('sv','sm','rs','rm'):reference(Path(sys.argv[1]),key)
