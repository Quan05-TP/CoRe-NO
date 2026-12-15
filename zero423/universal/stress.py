"""Frozen response diagnostics for CH and the three airfoil protocols.

All variants use the original fit and calibration. Replacements preserve the
total expert weight, including the weight on any substituted background.
"Half" imputes readings 1, 3, 5 and 7 (one-based) in each ordered bank of
eight. It leaves the layout in place. "Expected" imputes every reading.
"Noise" uses one fixed Gaussian draw per standardized driver program, shared
across seeds, query chunks and repeated views with exactly the same driver.
It measures sensitivity to 0.1 times the source OOF residual RMS at each
instrument. This is neither a physical sensor noise model nor a noise sweep.
"""
from hashlib import sha256

import numpy as np
import torch


def _gaussian(x, task, size):
    """Seed by exogenous inputs only. Never hash readings, outputs or queries.

    CH commands have the same powers, reordered within a plate. Sorting each
    time/plate bank makes paired programs share their noise. Unrelated cases
    with the same canonical driver also share it. Changes in preprocessing or
    floating point input bytes can change the seed across tasks or versions.
    """
    drivers = x[..., :-1].detach().cpu().numpy().astype('<f4', copy=True)
    if task == 'CH':
        commands = drivers[..., 8].reshape(len(x), -1, 8)
        drivers[..., 8] = np.sort(commands, axis=-1).reshape(len(x), -1)
    values = []
    for row in drivers:
        key = sha256(b'sparse-response-noise-v1' + row.tobytes()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(key[:16], 'little')))
        values.append(rng.standard_normal(size))
    return x.new_tensor(np.stack(values))


class Probe:
    """An inference-only wrapper for a fitted, calibrated universal.fit.Field."""

    def __init__(self, model):
        self.model = model
        self.tr, self.device = model.tr, model.device
        self.mu, self.scale = model.mu, model.scale
        if self.tr.task not in ('AR', 'AA', 'AG', 'CH') or not model.response:
            raise ValueError('expected an external-response protocol')
        if model.fixed != (self.tr.task == 'CH'):
            raise ValueError('unexpected source layout')
        if not hasattr(model, 'weights') or model.nets['Correction'].training:
            raise ValueError('calibrate and put the correction in inference mode first')
        if model.nets['Correction'].shifted:
            raise ValueError('the unperturbed correction must use true residual order')

    @torch.no_grad()
    def perturbations(self, x):
        net = self.model.nets['Correction']
        expected = net.expected(x)
        actual = x.index_select(1, net.ids)[..., -1]
        noise = _gaussian(x, self.tr.task, len(net.ids))
        half = actual.clone()
        half[:, ::2] = expected[:, ::2]

        def insert(values):
            y = x.clone()
            if self.tr.task != 'CH':
                # Retain any masked payload and leave all non-tap tokens intact.
                active = x.index_select(1, net.ids)[..., 7] > .5
                values = torch.where(active, values, actual)
            y[:, net.ids, -1] = values
            return y

        return dict(Half=insert(half), Noise=insert(actual+.1*net.rms*noise),
                    Expected=insert(expected))

    @torch.no_grad()
    def fields(self, x, q):
        m = self.model
        probes = m.at[None].expand(len(x), -1, -1) if m.fixed else q
        source = m.stack(x, probes)
        idx = {k:i for i,k in enumerate(m.keys)}

        def extend(y):
            return m.ext.at(q, y) if m.fixed else y

        def combine(values, key='risk'):
            return extend((values*m.weights[key]).sum(-1))

        def replace(expert, background):
            edited = source.clone()
            edited[..., idx[expert]] = source[..., idx[background]]
            return combine(edited)

        result = dict(
            Unified=combine(source),
            DropCorrection=replace('Correction', 'Anchor'),
            DropDirect=replace('Direct', 'Anchor'),
            DropKernel=replace('Kernel', 'KernelBlind'),
            Blind=combine(source, 'blind'),
            Equal=extend(source.mean(-1)),
            RidgeOnly=extend(source[..., idx['Kernel']]),
            AnchorOnly=extend(source[..., idx['Anchor']]),
            CorrectedOnly=extend(source[..., idx['Correction']]),
        )
        for name, changed in self.perturbations(x).items():
            # Both blind experts are unchanged. Keep the risk weights frozen.
            perturbed = torch.stack([
                source[..., i] if key in ('Anchor', 'KernelBlind')
                else m.nets[key](changed, probes)
                for i, key in enumerate(m.keys)
            ], -1)
            result[name] = combine(perturbed)
        return result
