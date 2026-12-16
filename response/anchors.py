"""Training-only reduced-order prior for repeated source probes."""
from itertools import combinations_with_replacement
import numpy as np
import torch
from torch import nn


def _basis(a, cap, tol=1.e-8):
    gram = a.T @ a / len(a)
    eig, u = np.linalg.eigh(gram)
    eig = eig[::-1].clip(min=0.)
    rank = min(cap, len(eig), 1 + int(np.searchsorted(eig.cumsum(), eig.sum()*(1.-tol))))
    vec = u[:, ::-1][:, :rank].copy()
    vec *= np.sign(vec[np.abs(vec).argmax(0), np.arange(rank)])
    return vec, np.maximum(np.sqrt(eig[:rank]), 1.e-6)


class AnchorTrend(nn.Module):
    """Shared layout only. All coefficients are reconstructed from training cases."""
    @classmethod
    def fit(cls, data, stats, device):
        r = data[0]
        q, x = r['q'], r['x']
        if (len(data) < 16 or len(r['sx']) or len(q) > 128 or x.size > 2048
                or any(i['x'].shape != x.shape or not np.array_equal(i['q'], q) for i in data)):
            return None
        self = cls()
        def store(name, v, dtype=torch.float32):
            self.register_buffer(name, torch.as_tensor(np.ascontiguousarray(v), dtype=dtype,
                                                       device=device), persistent=False)
        a = np.stack([i['x'] for i in data]).astype('float64').reshape(len(data), -1)
        sd = a.std(0).clip(min=1.e-6)
        centered = (a-a.mean(0))/sd
        proj, scale = _basis(centered, 8, 1.e-9)
        z = (centered @ (proj/scale)).clip(-6, 6)
        tri = np.array(list(combinations_with_replacement(range(z.shape[1]+1), 3)))
        phi = np.column_stack([np.ones(len(z)), z])[:, tri].prod(-1)
        fields = (np.stack([i['y'] for i in data])-stats[0])/stats[1]
        # Fit the field directly in the small polynomial design, without test labels.
        mu = fields.mean(0)
        rhs = (fields-mu).reshape(len(a), -1)
        coef = np.linalg.solve(phi.T@phi + 1.e-7*len(a)*np.eye(len(tri)), phi.T@rhs)
        scale_y = (rhs-phi@coef).reshape(fields.shape).std((0, 1)).clip(1.e-5, 1.)
        store('q', q)
        store('xm', a.mean(0))
        store('proj', proj/scale/sd[:, None])
        store('indices', tri.T.copy(), torch.long)
        store('coef', coef)
        store('mu', mu)
        store('scale_y', scale_y)
        return self

    def forward(self, b):
        z = ((b['x'].flatten(1)-self.xm)@self.proj).clamp(-6., 6.)
        z = torch.cat((torch.ones_like(z[:, :1]), z), 1)
        poly = z[:, self.indices].prod(1)
        v = self.mu + (poly@self.coef).reshape(len(z), *self.mu.shape)
        d2 = (b['q'][:, :, None]-self.q).square().sum(-1)
        inv = 1./(d2+1.e-12)
        return (inv/inv.sum(-1, keepdim=True))@v, self.scale_y
