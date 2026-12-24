"""Retry Nyström readout with batch-size independent matrix dispatch.

Run under the original pinned worker environment. No change to landmarks,
fitting, the calling worker's tolerance, data or RNG. This adapter is used
only on the missing Nyström export. See NUMERICS.md for invocation.
"""
import torch


def constant_block(fitted, size=4096):
    def block(z):
        n = z.shape[0]
        if n == size:
            return fitted(z)
        if not 0 < n < size:
            raise ValueError(n)
        zeros = z.new_zeros((size - n, z.shape[1]))
        return fitted(torch.cat((z, zeros), 0))[:n]
    return block


def install(module):
    fit = module.nystrom

    def stable(*args, **kwargs):
        return constant_block(fit(*args, **kwargs))

    module.nystrom = stable
