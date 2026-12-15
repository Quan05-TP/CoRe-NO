"""Fit a frozen background, a response lift and the two matched controls."""
from types import SimpleNamespace

import numpy as np
import torch
import engine
from engine import View, require, load, dump, digest, to_tensor
from universal.model import Anchor
from universal.kernel import Kernel
from universal.response import Correction
from universal.extend import Extension
from universal.risk import calibrate, aggregate

AIR = ('AR', 'AA', 'AG')
RESPONSE = AIR + ('CH',)
MAKE = engine.make


def models(tr, device, width, blind, key):
    if key in ('Anchor', 'Direct'):
        return Anchor(tr, width, response=key=='Direct').to(device)
    if key == 'Correction':
        return Correction(tr, blind, width).to(device)
    if key == 'MIMO':
        return engine.create(key, tr.task, tr.din, tr.dout, width).to(device)
    raise ValueError(key)


def variants(task):
    return ['Anchor', 'MIMO']+(['Direct', 'Correction'] if task in RESPONSE else [])


class Field:
    def __init__(self, train, nets, device):
        self.tr = train
        self.device = device
        self.response = train.task in RESPONSE
        self.fixed = train.q.ndim == 2 and train.mask is None
        self.nets = dict(Anchor=nets['Anchor'], KernelBlind=Kernel(train, device, response=False))
        if self.response:
            self.nets.update(MIMO=nets['MIMO'], Direct=nets['Direct'], Correction=nets['Correction'],
                             Kernel=Kernel(train, device))
            self.blind = 2
        else:
            self.nets['Kernel'] = self.nets.pop('KernelBlind')
            self.nets['MIMO'] = nets['MIMO']
            self.blind = 3
        self.keys = list(self.nets)
        self.ext = None
        if self.fixed:
            self.at = to_tensor(train.q, device)
            self.ext = Extension(train, device)
            self.idw = Kernel(train, device, spatial='idw')
        self.scale = to_tensor(train.ys, device)
        self.mu = to_tensor(train.ym, device)

    def stack(self, x, q):
        return torch.stack([net(x, q) for net in self.nets.values()], -1)

    def shift(self, x):
        # Move standardized innovations within each bank of eight sensors.
        z = x.clone()
        net = self.nets['Correction']
        pred = net.expected(x)
        r = (x[:, net.ids, -1]-pred)/net.rms
        z[:, net.ids, -1] = pred+net.rms*r.reshape(len(x), -1, 8).roll(4, 2).flatten(1)
        return z

    @torch.no_grad()
    def calibrate(self, val, batch=16):
        require(val.name == 'val', 'requires validation data')
        rows = []
        for first in range(0, val.n, batch):
            i = slice(first, first+batch)
            x = to_tensor(val.observations(i), self.device)
            q = (to_tensor(val.q[i], self.device) if val.q.ndim == 3 else
                 to_tensor(val.q, self.device)[None].expand(len(x), -1, -1))
            y = (to_tensor(val.y[i], self.device)-self.mu)/self.scale
            diff = (self.stack(x, q)-y[..., None]).double()
            weight = torch.ones_like(y[..., 0])
            if val.mask is not None:
                weight *= to_tensor(val.mask[i], self.device)
            if val.weight is not None:
                weight *= to_tensor(val.weight if val.weight.ndim==1 else val.weight[i], self.device)
            require((weight.sum(1)>0).all(), 'positive validation weight')
            weight = weight.double()/weight.sum(1, True).double()
            rows.append(torch.einsum('bqci,bqcj,bq->bcij', diff, diff, weight).cpu().numpy())
        g = aggregate(np.concatenate(rows), val.groups, val.stations)
        c = calibrate(g, self.blind)
        k = self.nets['Kernel']
        return dict(channels=c, experts=self.keys, kernel=getattr(k, 'kernels', None),
                    ridge=k.ridge, spatial=None if self.ext is None else self.ext.diagnostics)

    def set_weights(self, record):
        require(self.keys == record['experts'], 'changed expert order')
        self.weights = {key:to_tensor(np.array([a[key] for a in record['channels']]), self.device)
                        for key in ('blind', 'raw', 'risk')}

    def fields(self, x, q):
        stack = self.stack(x, q)
        out = dict(zip(self.keys, stack.unbind(-1)))
        out['Average'] = stack.mean(-1)
        out['Raw'] = (stack*self.weights['raw']).sum(-1)
        out['Risk'] = (stack*self.weights['risk']).sum(-1)
        if self.fixed:
            probes = self.at[None].expand(len(x), -1, -1)
            a = self.stack(x, probes)
            out['IDW'] = self.idw(x, q)
            out['ExtendedMean'] = self.ext.at(q, a.mean(-1))
            out['ExtendedKernel'] = self.ext.at(q, a[..., self.keys.index('Kernel')])
            out['Unified'] = self.ext.at(q, (a*self.weights['risk']).sum(-1))
        else:
            a, probes = stack, q
            out['Unified'] = out['Risk']
        if self.response:
            blind = (a*self.weights['blind']).sum(-1)
            shifted = (self.stack(self.shift(x), probes)*self.weights['risk']).sum(-1)
            out['Blind'] = self.ext.at(q, blind) if self.fixed else blind
            out['Shifted'] = self.ext.at(q, shifted) if self.fixed else shifted
            out['NoGate'] = self.ext.at(q, (a*self.weights['raw']).sum(-1)) if self.fixed else out['Raw']
        return out


def construct(tr, folder, args, device, seed, fit=False, frozen=None):
    nets, fits = {}, {}
    for m in variants(tr.task):
        def make(row, train, a, d):
            return models(train, d, a.width, nets.get('Anchor'), row['method'])
        run = f'{tr.task}-{m}-{seed}'
        d = folder/run
        if fit:
            if (d/'fit.json').exists():
                result = load(d/'fit.json')
            else:
                print('train', device, run, flush=True)
                row = dict(task=tr.task, seed=seed, method=m, run=run)
                engine.make = make
                try:
                    result = engine.fit(row, d, args, device)
                finally:
                    engine.make = MAKE
            require(result['run']==run, 'wrong prior receipt')
            fits[m] = {k:result[k] for k in ('run', 'parameters', 'seconds', 'peak_bytes', 'sha256')}
            fits[m]['best'] = float(min(h['score'] for h in result['history']))
        else:
            fits[m] = frozen['fits'][m]
        path = d/'best.pt'
        require(digest(path) == fits[m]['sha256'], 'checkpoint changed')
        net = models(tr, device, args.width, nets.get('Anchor'), m)
        state = torch.load(path, map_location=device, weights_only=True)
        if m == 'Correction':
            for key, v in nets['Anchor'].state_dict().items():
                require(torch.equal(v, state['anchor.'+key]), 'background modified')
        net.load_state_dict(state)
        nets[m] = net.eval()
    return Field(tr, nets, device), fits
