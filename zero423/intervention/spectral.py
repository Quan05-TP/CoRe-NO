"""Two public linear fixed-domain probes. No solution snapshots at inference.

Both arms fit a diagonal sine-basis response with the same 64 exterior
source locations and one least-squares system. The paired arm also penalizes
residual differences along fixed disjoint source edges. The controls and
paired fits spend the same matrix operations, even for a zero penalty.
"""
import numpy as np
import torch


def basis(device):
    k = torch.arange(1, 33, dtype=torch.float64, device=device)
    z = torch.arange(64, dtype=k.dtype, device=device)/63
    return torch.sin(torch.pi*z[:,None]*k)


def indices():
    i,j = np.indices((64,64))
    exterior = (np.maximum(abs(i-31.5), abs(j-31.5)) >= 16) & (i>0)&(j>0)&(i<63)&(j<63)
    return np.sort(np.random.default_rng(455001).choice(np.flatnonzero(exterior),64,replace=False))


def modes(x, b):
    a = torch.as_tensor(x[...,2].reshape(-1,64,64),dtype=b.dtype,device=b.device)
    return ((b.T@a@b)/(31.5**2)).flatten(1)


def probes(b, ids):
    return (b[ids//64,:,None]*b[ids%64,None,:]).flatten(1)


def source(path):
    # Read only the permitted columns of the output for the fit. Never use
    # the full output to standardize the sparse labels or select frequencies.
    with np.load(path,allow_pickle=False) as f:
        return f['x'],f['y'][:,indices(),0].copy(),f['group'].astype(str)


@torch.no_grad()
def fit(x,y,seed,device,paired):
    b = basis(device)
    z = modes(x,b)
    scale = z.square().mean(0).sqrt()
    active = scale > scale.max()*1.e-6
    z = z[:,active]/scale[active]
    a = probes(b,torch.tensor(indices(),device=device))[:,active]
    v = torch.as_tensor(y,dtype=b.dtype,device=device)
    order = torch.tensor(np.random.default_rng(seed).permutation(len(z)),device=device)
    def augment(m):
        e = m[order]
        return torch.cat((e, (e[::2]-e[1::2])*(float(paired)*.5)))
    Z,Y = augment(z),augment(v)
    gram=(Z.T@Z)*(a.T@a)
    rhs=((Z.T@Y)*a.T).sum(1)
    coef = torch.linalg.solve(gram+torch.eye(len(gram),dtype=b.dtype,device=device)*gram.diag().mean()*1.e-12,rhs)
    out = torch.zeros_like(scale)
    out[active]=coef/scale[active]
    return dict(weights=out.cpu(),sigma=float(v.std(unbiased=False)),rank=int(active.sum()))


@torch.no_grad()
def evaluate(state, x, y, groups, device):
    b=basis(device)
    p = (b@(modes(x,b)*state['weights'].to(device)).view(-1,32,32)@b.T).flatten(1)
    y = torch.as_tensor(y[...,0],dtype=p.dtype,device=device)
    center = torch.arange(64,device=device).sub(31.5).abs()<16
    ids = (center[:,None]&center[None,:]).flatten()
    r = ((p-y)/state['sigma'])[:,ids]
    def pack(m, names):
        loss=m.square().mean(1).cpu().tolist()
        return dict(mse_by_group={str(g):[v] for g,v in zip(names,loss)},
                    error=float(np.sqrt(np.mean(loss))), groups=len(loss))
    return dict(test=pack(r,groups),difference=pack(r[::2]-r[1::2],groups[::2]),
                signal=pack(((y[::2]-y[1::2])/state['sigma'])[:,ids],groups[::2]))
