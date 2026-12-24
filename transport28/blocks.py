"""Use a 4096-row matrix dispatch even for a partial Nyström chunk.

As in H25, no changes to landmarks, solver, tolerance or random stream.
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
