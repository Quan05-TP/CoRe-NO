"""Additional wave prior with two reflective x and two open y faces.

Random compact initial annuli and smooth/discontinuous/interface material.
No target density field or reference trajectory is used for construction.
"""
from pathlib import Path
import sys,time,math
import numpy as np
import torch
from . import riemann
def domain(batch,n,device,gen):
    def u(a=0.,b=1.):
        return a+(b-a)*torch.rand((batch,1,1),device=device,generator=gen)
    def choice(k):
        return torch.randint(k,(batch,1,1),device=device,generator=gen)
    axis=(torch.arange(n,device=device)+.5)*2/n-1
    x,z=axis[None,:,None],axis[None,None,:]
    def material():
        a,b=(x+1)/2,(z+1)/2
        mix=(1-a)*((1-b)*u(1,7)+b*u(1,7))+a*((1-b)*u(1,7)+b*u(1,7))
        f=u(1,7)
        bump=f+(u(1,7)-f)*torch.exp(-.5*((x-u(-1,1)).square()+
                    (z-u(-1,1)).square())/u(.1,5).square())
        g=torch.randn((batch,1,12,12),generator=gen,device=device)
        fine=torch.nn.functional.interpolate(g,size=(n,n),mode="bicubic",align_corners=False)[:,0]
        noise=(f+fine*.11).clamp(.5,8.)
        mode=choice(4)
        return torch.where(mode==0,mix,torch.where(mode==1,bump,torch.where(mode==2,noise,f)))
    axis=torch.where(choice(2)==0,x,z)
    rho=torch.where(axis<u(-.94,.94),material(),material()).contiguous()
    p=torch.zeros_like(rho)
    count=1+choice(4)
    for j in range(4):
        r=((x-u(-.9,.9)).square()+(z-u(-.9,.9)).square()).sqrt()
        width=u(.055,.15)
        radius=u(.07,.245)
        a=(r-radius)/width
        shape=torch.where(choice(2)==0,1+torch.cos(math.pi*a),1+.5*torch.cos(math.pi*a))
        p+=u(.5,2.)*shape*((a.abs()<=1.)&(count>j))
    mode=choice(2)
    count=mode*(1+choice(15))
    for j in range(15):
        a=u(-math.pi/4,math.pi/4)
        dx=x-u(-1,1)
        dz=z-u(-1,1)
        aa=(a.cos()*dx-a.sin()*dz)/u(.025,.30)
        bb=(a.sin()*dx+a.cos()*dz)/u(.025,.30)
        inside=(aa.square()+bb.square()<1)&(count>j)
        rho=torch.where(inside,u(-1.,10.).exp(),rho)
        p.masked_fill_(inside,0.)
    return p,rho,mode.flatten()

def simulate(root,slot,nb=192,bs=512,n=260):
    torch.set_num_threads(1)
    target=root/"reflect"
    target.mkdir(exist_ok=True)
    start=time.monotonic()
    for i in range(nb):
        path=target/f"s{slot:02d}.{i:04d}.npz"
        if path.exists():continue
        seed=7515000+8*i+slot
        data=riemann.rollout(n,bs,seed,i==0,True)
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            d={k:v.cpu().numpy()for k,v in data.items()}
            np.savez(f,**d,n=n,seed=seed)
        tmp.replace(path)
        if i%16==0 or i==nb-1:
            print(slot,i,round(time.monotonic()-start,2),d["x"].std(),d["y"].std(),flush=True)
    print("CONTRAST COMPLETE",slot,flush=True)
if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
