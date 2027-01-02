"""Factorial Vessel development study. Uses only H441 train and validation features."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from infer60 import recover442 as q, test443
from infer60.registry import ar, save

# Paired controls. R=regularized inverse. G=first-order step.
ARMS = ('RR_dir','RG_dir','GR_dir','GG_dir','RR_shift','RR_pixel','RR_coord','RR_none')
SEEDS = (20271, 87011, 31723)

def features(u, mode):
    if mode=='dir':
        return u
    if mode=='none':
        return torch.zeros_like(u)
    if mode=='pixel':
        return u[:1].expand_as(u).contiguous()
    if mode=='shift':
        return u.view(-1,128,128).roll((34,49),(-2,-1)).flatten(1)
    if mode=='coord':
        t=torch.linspace(-1.,1.,128,device=u.device)
        x,y=torch.meshgrid(t,t,indexing="ij")
        z=[x,y,x.square()+y.square(),x*y,x.square(),y.square(),x.abs(),y.abs(),x**3,y**3,
           x.square()*y,x*y.square(),(x+y).abs()]
        z=torch.stack(z).flatten(1)
        assert z.shape == u.shape
        return (z-z.mean(1,keepdim=True))/z.std(1,keepdim=True)
    raise ValueError(mode)

class Controlled(q.Decode):
    def __init__(self,home,name):
        super().__init__(home,"joint")
        self.key=name
        self.hint,self.solve=name.split('_')[0]
        self.geom=features(self.geom,name.split('_')[1])
        if 'G' in (self.hint,self.solve):
            G=q.matrix(home,q.meta(home),'G')
            v=torch.ones(len(G),device=G.device)
            for _ in range(30):
                out=v@G
                lam=out.norm()
                v=out/lam
            self.step=1./(1.1*lam)
            self.G=G*self.step
    def update(self,kind,x,diff):
        if kind=='R':
            return x[:,14]+self.apply_filter(diff,1)-diff
        return x[:,16]*self.step-self.grad(diff)
    def forward(self,x,record=False):
        history=((x-self.stats[0])/self.stats[1]).clamp(-10.,10.)
        stat=self.geom.expand(len(x),-1,-1)
        current=x[:,self.fallback]
        offset=x[:,12]
        stages=[]
        for block in self.parts:
            hint=self.update(self.hint,x,current-offset)
            aux=torch.stack([current*2.-.4,(hint*16.).clamp(-6.,6.)],1)
            inputs=torch.cat([history,stat,aux],1).view(len(x),32,128,128).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda",enabled=True,dtype=torch.bfloat16):
                change,gate,_=block(inputs).unbind(1)
            proposal=current+.16*change
            correction=self.update(self.solve,x,proposal-offset)
            current=(proposal+(gate+1.).sigmoid()*correction).clamp(-.15,1.15)
            stages.append(current)
        return stages if record else current.clamp(0.,1.)

def run(root,home,slot,limit=5600):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    data=q.load(home)
    x,y,n=data
    assert n==2520 and len(x)-n==171
    for i,seed in enumerate(SEEDS):
        key=ARMS[slot ^ (0,5,3)[i]]
        label=f"{key}_{seed}"
        record=root/(label+'.json')
        target=root/(label+'.npz')
        if record.is_file():
            row=ar.get(record)
            assert row['sha']==ar.stamp(target) and row['steps']==limit
            continue
        torch.manual_seed(seed)
        t=time.monotonic()
        net=Controlled(home,key).cuda().to(memory_format=torch.channels_last)
        torch.cuda.synchronize()
        setup=time.monotonic()-t
        fit=test443.train(net,*data,seed,limit,0.,16,label)
        pred,sec=q.test(net,x[n:])
        relative=(pred-y[n:]).norm(dim=1)/y[n:].norm(dim=1)
        sha=save(target,relative=relative.cpu().numpy(),prediction=pred.cpu().numpy(),
                 **{k:v.cpu().numpy()for k,v in net.state_dict().items()})
        row=dict(slot=slot,seed=seed,method=key,relative=float(relative.mean()),sha=sha,setup=setup,inference=sec,**fit)
        ar.put(record,row)
        print("end",row,flush=True)
        del net,pred

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('slot',type=int,choices=range(8))
    p.add_argument('--home',type=Path,default=Path.cwd())
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    run(args.output,args.home,args.slot)
