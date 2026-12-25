"""Cross projection scale, camera offset and frame spacing at one state."""
import math
from pathlib import Path
import numpy as np
import torch
from aperture32 import sources as S
from escape30 import curriculum
from inverse29.sampling import uniform


class Sample(S.Flow):
    def maps(self,widths):
        project=lambda n:torch.tensor(uniform(n),dtype=torch.float32,device=self.q.device)
        assert all(self.n>=w>=20 and (self.n-w)%2==0 for w in widths)
        self.measure={w:project(w)for w in widths}
        self.vertical=project(self.m)

    def views(self,shifts):
        v=self.real(self.q[:,3:])[:,0,:,:,:self.m+1]
        temp=.5*(v[...,1:]+v[...,:-1])+1.-self.z
        n,h=self.n,self.m
        i,j,l=shifts.unbind(-1)
        rows=torch.arange(self.b,device=v.device)[:,None,None,None]
        line=torch.arange(n,device=v.device)
        x=(line[None,None,:,None]+i[:,:,None,None])%n
        y=(line[None,None,None,:]+j[:,:,None,None])%n
        z=l[:,:,None,None]
        layer=(temp[rows,x,y,z]+temp[rows,x,y,z+1])*.5
        upright=temp[rows[:,:,:,0],x[:,:,:,0],j[:,:,None]]
        rr=[]
        for w,m in self.measure.items():
            a=(n-w)//2
            s=slice(a,a+w)
            p=m@layer[:,:,s,s]@m.T
            q=m@upright[:,:,s]@self.vertical.T
            rr.append(torch.stack([p,q],2))
        return torch.stack(rr,1)


@torch.no_grad()
def make(dest,seed,batches=24,batch=16,copies=16,side=48,h=24,
         widths=(48,36,24,20),gaps=(40,10,23),device="cuda",varied=True,skip=0):
    assert copies%4==0
    torch.set_num_threads(1)
    with curriculum.exact():
        model=Sample(batch,device,seed,side,h)
        model.maps(widths)
        if not varied:model.draw=S.C.Reference.draw.__get__(model)
        buf=[]
        info=[]
        maxerr=np.zeros(2)
        for b in range(skip+batches):
            warm=(510,870,1310,1750)[b%4]
            model.reset()
            sample=lambda n:torch.randint(n,(batch,copies),generator=model.g,device=device)
            z=int(round(.25*h))
            pos=torch.stack([sample(side),sample(side),sample(h-2*z-1)+z],-1)
            if b<skip:continue
            relevant={warm+j*g for g in gaps for j in range(-4,3)}
            frames={}
            for t in range(max(relevant)+1):
                if t in relevant:frames[t]=model.views(pos)
                if t<max(relevant):model.step()
            maxerr=np.maximum(maxerr,model.error())
            assert maxerr.max()<5.e-5 and torch.isfinite(model.q).all()
            batches_of_views=[]
            for g in gaps:
                f=torch.stack([frames[warm+j*g]for j in range(-4,3)],4)
                batches_of_views.append(S.read_frames(f).cpu().numpy())
            a=np.stack(batches_of_views,1)
            assert a.shape==(batch,len(gaps),len(widths),copies,2,493)
            assert np.max(abs(a))<4.
            buf.append(a)
            info.extend([warm]*batch)
            print("resolution",side,"batch",b+1,batches,"age",warm,
                  "wall and divergence",*np.round(maxerr,8),flush=True)
        S.store(dest,np.concatenate(buf),seed,side=side,h=h,ages=info,
                gaps=gaps,widths=widths,varied=varied,maxerr=maxerr)


def chunks(root,name):
    from aperture32 import data as D
    with np.load(root/("Width"+name+".npz"))as f:
        v=f["values"]
        for i,w in enumerate(f["widths"]):
            for k,t in enumerate(f["gaps"]):
                for j,d in enumerate(("H","V")):
                    x=v[:,k,i,:,j].reshape(-1,493)
                    yield "Width"+d+str(w)+"g"+str(t),D.unpack(x),np.repeat(np.arange(len(v)),v.shape[3])
