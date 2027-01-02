"""Capacity-matched train/validation test of the missing spectral bands."""
from pathlib import Path
import sys,time,json
import torch
import numpy as np
from stage import sha
from fit522 import pack,run,select
from restoration import Restore
from contrasts522 import Fusion

ARMS=('narrow-stack','wide-stack','narrow-moment','wide-moment')
class Inputs:
    def __init__(self,h,v,extra):
        self.h=h
        self.v=v
        self.extra=extra
        self.device=h.device
        assert h.device==v.device==extra.device and len(h)==len(v)==len(extra)
    def __len__(self):return len(self.h)
    def __getitem__(self,j):return Inputs(self.h[j],self.v[j],self.extra[j])
    def split(self,n):
        return (Inputs(a,b,c)for a,b,c in zip(self.h.split(n),self.v.split(n),self.extra.split(n)))
    def float(self):
        # Do not duplicate a 36 GiB resident tensor just to join its channels.
        return torch.cat((self.h,self.extra),1).float(),self.v.float()

class Extended(Fusion):
    def __init__(self,arm,width,depth):
        band,mode=arm.split('-')
        super().__init__(mode,width,depth)
        self.wide=band=='wide'
        self.net=Restore(36,width,12,depth)
    def assemble(self,h,z):
        assert h.size(1)==23
        t,base,delta=super().assemble(h[:,:20],z)
        side=h[:,20:]
        if not self.wide:side=torch.zeros_like(side)
        return torch.cat((t,side.clamp(-8.,8.),torch.zeros_like(side[:,:1])),1),base,delta

def factory(home,task,arm,width,depth,scale):
    assert arm in ARMS and scale is None
    return Extended(arm,width,depth).cuda().to(memory_format=torch.channels_last)

def reader(directory):
    def wide(path,kind,arm,scale=None):
        assert scale is None
        item,cue,_=pack(path,kind,arm.split('-')[1])
        dest=torch.empty(len(item),3,256,256,device='cuda',dtype=torch.half)
        for j in range(4):
            d=directory/kind/str(j)
            r=json.loads((d/'done.json').read_bytes())
            assert r['split']==('train' if kind=='expanded' else 'val')
            assert r['kind']==kind and r['shard']==j and r['task']==path.name and r['initial']<.00001
            p=d/'wide.npy'
            assert sha(p)==r['hashes'][p.name]
            a=np.load(p,mmap_mode='c')
            assert a.dtype==np.float16 and a.shape==(len(item)//4,3,256,256)
            for i in range(0,len(a),128):
                b=torch.from_numpy(a[i:i+128]).cuda()
                dest[j+4*i:j+4*(i+len(b)):4].copy_(b)
        return Inputs(item.x,item.v,dest),cue,None
    return wide

def execute(root,slot,seed,steps):
    home=root.parent
    task='sv'if slot<4 else 'sm'
    deadline=time.monotonic()+3600
    while not all((home/'wide530'/f'slot{i}.json').exists()for i in range(slot//4*4,slot//4*4+4)):
        if time.monotonic()>=deadline:raise TimeoutError('wide530')
        time.sleep(3.)
    directory=select(home,task,'wide530')
    run(root,slot,ARMS[slot%4],seed,steps,0,loader=reader(directory),factory=factory)
if __name__=='__main__':execute(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
