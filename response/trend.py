"""Small separable source-only trend. Geometry, drivers and query basis are public."""
import numpy as np
import torch
from torch import nn
from .anchors import _basis


def describe(x, valid):
    # Preserve low-order changes of boundary features along each coordinate.
    w = valid.to(x)[...,None]
    z = torch.cat((x[..., :2], x[..., 2:].asinh()), -1)
    n = w.sum(1).clamp_min(1)
    mu = (z*w).sum(1)/n
    offset = (z-mu[:, None])*w
    return torch.cat((mu, (offset.square().sum(1)/n).sqrt(),
                      (offset.transpose(1,2)@offset[..., :2]/n[..., None]).flatten(1)), -1)


def spatial(q):
    x,y = (2*q-1.).unbind(-1)
    return torch.stack((torch.ones_like(x), x, y, x*y, x.square(), y.square(),
                        x.square()*y, y.square()*x, x**3, y**3),-1)


class SourceTrend(nn.Module):
    @classmethod
    def fit(cls, data, stats, device):
        # Bound preprocessing even on very long time series.
        ids = np.linspace(0,len(data)-1,min(1024,len(data)),dtype=int)
        rows = [data[int(i)] for i in ids]
        if len(rows)<16:
            return None
        self = cls()
        def store(name, x):
            self.register_buffer(name, torch.as_tensor(x.copy(),device=device,dtype=torch.float32),
                                 persistent=False)
        def descr(r):
            x = torch.as_tensor(r['x'])[None]
            return describe(x,torch.ones(x.shape[:2],dtype=torch.bool))[0].numpy()
        obs = np.stack([descr(r) for r in rows]).astype('f8')
        center, scale = obs.mean(0), obs.std(0).clip(min=1.e-4)
        norm = (obs-center)/scale
        axes, sd = _basis(norm,6,1.e-5)
        proj = axes/(sd.clip(min=.01)*scale[:,None])
        z = ((obs-center)@proj).clip(-5.,5.)
        phi = np.column_stack((np.ones(len(z)),z,z**2))
        d = phi.shape[1]*10
        gram, rhs = np.zeros((d,d)), np.zeros((d,len(stats[0])))
        for i,r in enumerate(rows):
            y = (r['y']-stats[0])/stats[1]
            g = spatial(torch.as_tensor(r['q'])).numpy().astype('f8')
            w = (r['w']/r['w'].sum())[:,None]
            gram += np.kron(np.outer(phi[i],phi[i]),g.T@(w*g))
            rhs += np.kron(phi[i,:,None],g.T@(w*y))
        beta = np.linalg.solve(gram+1.e-4*len(rows)*np.eye(d),rhs)
        store('center',center)
        store('proj',proj)
        store('beta',beta.reshape(phi.shape[1],-1))
        self.channels = rhs.shape[1]
        return self

    def forward(self,b):
        desc = describe(b['x'],b['xm'])
        z = ((desc-self.center)@self.proj).clamp(-5.,5.)
        phi = torch.cat((torch.ones_like(z[:,:1]),z,z.square()),-1)
        coef = (phi@self.beta).reshape(len(z),10,self.channels)
        return spatial(b['q'])@coef, 1.
