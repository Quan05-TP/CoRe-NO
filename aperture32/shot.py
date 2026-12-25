"""Generate the same band/position intervention family for all layouts."""
import numpy as np
import torch
from resolve31.scatter import Scatter,N
from escape30 import curriculum
from . import sources as S


class Shot(Scatter):
    def read(self):
        self.medium()
        u=self.draw
        n=self.n
        self.past.zero_()
        self.u.zero_()
        band=(5*u()).long().flatten()
        base=self.bands.index_select(0,band)
        # Vary the shot location relative to the tile. The aperture
        # also acts as a different anti-aliasing filter across widths.
        shift=(u(-1.,1.)*(u()<.61)).flatten()
        step=21
        origin=336
        lag=(u(-22.,22.)*(u()<.45)).round().long().flatten()
        group=torch.arange(n,device=self.device)
        cols=[N//2-w//2+torch.round(shift*w*.415).long()[:,None]+
              torch.arange(w,device=self.device)[None] for w in (60,100)]
        assert cols[1].max()<N and cols[1].min()>=0
        times=torch.arange(0,origin+step*8+1,device=self.device)[None]
        inp=(times-lag[:,None]).clamp(0,base.size(1)-1)
        pulse=base.gather(1,inp)*(times>=lag[:,None])
        frames=[]
        for i,s in enumerate(pulse.unbind(1)):
            self.wall[:,0,0].copy_(s)
            self.go()
            if i<origin or (i-origin)%step:continue
            parts=[]
            for w,ix in zip((60,100),cols):
                a=self.u[group[:,None],ix,72-w//2:72+w//2]
                parts.append(a.reshape(n,20,w//20,20,w//20).mean((2,4)))
            frames.append(torch.stack(parts,1))
        # Reduce without using hidden values for normalization.
        q=torch.stack(frames,2)
        data=torch.stack((q[:,:,:7],q[:,:,2:]),2).flatten(1,2)
        return S.read_frames(data),band


@torch.no_grad()
def simulate(dest,seed,batches,batch=96,device="cuda"):
    torch.set_num_threads(1)
    with curriculum.exact():
        sim=Shot(batch,device,seed)
        result=[]
        for j in range(batches):
            q,f=sim.read()
            assert q.shape==(batch,4,493)
            result.append((q.cpu().numpy(),f.cpu().numpy()))
            if j%8==7 or not j:print("shot",j+1,batches,flush=True)
        a,b=map(np.concatenate,zip(*result))
        S.store(dest,a,seed,bands=b)
