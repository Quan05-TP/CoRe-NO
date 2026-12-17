"""Structure-based dispatch for the six public adapters.

The token schema encodes physical knowledge. This implements the declared
structure route independently of the system name. It is defined only for
these schemas and raises on unrecognized inputs. Never use performance
numbers to dispatch. The actual replay ran each corresponding arm directly.
"""
import torch
from . import mesh, runner


@torch.no_grad()
def choose(train):
    """Use covariates, channel mask, quadrature and support positions only."""
    packet = runner.visible(train)
    if any(packet[k].numel() for k in ('sx', 'sy', 'mask')) or packet['tm'].any() or packet['ctx'].any():
        raise ValueError('only external tokens are permitted')
    if mesh.applicable(packet):
        return 'Continuity'
    cm = packet['cm']
    x, mask = packet['x'], packet['xm']
    c = int(cm[0].sum())
    if not torch.equal(cm, (torch.arange(4, device=cm.device)<c).expand_as(cm)):
        raise ValueError('expected a fixed contiguous list of channels')
    v = x[mask]
    if not torch.isfinite(v).all():
        raise ValueError('nonfinite token')
    if c == 4 and x.shape[1] == 240 and mask.all() and (v[:, 2]==1).all() and (v[:, 7]==0).all():
        return 'Flow'
    if c == 2:
        inlet = (x[..., 2]==1) & (x[..., 3]==0) & mask
        rim = (x[..., 2]==0) & (x[..., 3]==1) & mask
        if ((inlet | rim)==mask).all() and (inlet.sum(1)>=2).all() and (rim.sum(1)>=5).all() and (
                v[:, 6]>0).all() and (x[..., 4:6][rim]==0).all():
            return 'Flow'
    if c in (1, 2):
        bc = v[:, 2:2+3*c].reshape(-1, c, 3)
        natural = bc[:, :, 1]
        if (((natural==0) | (natural==1)).all() and
                (v[:, 2+3*c:]==0).all() and (mask.sum(1)>=4).all()):
            return 'WeakModes'
    raise ValueError('unsupported external token schema')


def fit(train, val, seed, seconds=30.):
    """Fit exactly one arm with the shared budget, no model search."""
    return runner.run(train, val, 'structure', choose(train), seed, seconds)


if __name__ == '__main__':
    import argparse
    from . import data
    from .compare_public import ROUTE

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    import json
    from pathlib import Path
    summary = {}
    for task in ROUTE:
        a, _, meta = data.get_data(args.root, task, 'cpu', train_count=512, val_count=96,
                                    validation='center' if task in data.CENTERS else 'auto')
        arm = choose(a)
        if arm != ROUTE[task]:
            raise ValueError('unmatched structure on '+task)
        summary[task] = dict(arm=arm, train=meta['train_sha256'])
        print(task, arm, flush=True)
    with Path(args.out).open('x') as f:
        json.dump(summary, f, sort_keys=True, indent=2)
