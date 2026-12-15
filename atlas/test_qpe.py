"""Independent dense-reference and data-flow checks for atlas.qpe."""
import itertools
import math
import unittest

import torch

from .qpe import (QPE, Readout, _prior_shift, leaf_cross_covariance,
                  likelihood, tree_posterior)


def batch(points=21, candidates=5, device='cpu'):
    b = 2
    def draw(*dims):
        return torch.rand(b, *dims, device=device)
    return dict(x=draw(41,8), xm=draw(41)>.2, q=draw(points,2),
                sx=draw(candidates,2), sy=draw(candidates,32),
                mask=draw(candidates)>.5, tm=draw(32)>.25,
                ctx=draw(32), cm=draw(4)>.1, w=draw(points))


class TestOperator(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1207)

    def test_forward_and_backward(self):
        for variant in ('QPE','OneComponent','NoCompression','EnergyRank',
                        'NoClosure','BoundaryOnly','NoGain','FlatTree'):
            b = batch()
            model = QPE(variant, width=32)
            model._counter = 3
            out = model(b)
            y = torch.randn_like(out['mean'])
            loss = (out['nll'](y) + out['mean'].square().mean()
                    + out['aux'] + out['gain'].mean())
            loss.backward()
            self.assertTrue(torch.isfinite(loss).all(), variant)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                for p in model.parameters()), variant)
            self.assertTrue((out['var']>0).all(), variant)

    @torch.no_grad()
    def test_mask_and_chunk_invariance(self):
        model = QPE(width=32).eval()
        b = batch()
        full = model(b)
        valid = b['mask'].unsqueeze(-1) & b['tm'][:,None]
        b['sy'][~valid] = float('nan')
        changed = model(b)
        for name in ('gain','mean','var'):
            torch.testing.assert_close(full[name],changed[name])
        b['q'],b['w'] = b['q'][:,:8], b['w'][:,:8]
        short = model(b)
        for name in ('mean','var'):
            torch.testing.assert_close(full[name][:,:8],short[name])
        b['sy'][valid] += 1.
        reveal = model(b)
        self.assertGreater((reveal['mean']-short['mean']).abs().max().item(),1e-5)

    def test_no_sensors(self):
        model = QPE(width=32)
        b = batch(candidates=0)
        out = model(b)
        self.assertNotIn('gain',out)
        out['nll'](torch.randn_like(out['mean'])).backward()
        self.assertGreater(model.edge[-1][-1].weight.grad.norm().item(),0.)

    @torch.no_grad()
    def test_partition_and_rank_controls(self):
        model = QPE(width=32)
        b = batch()
        b['swap_partition'] = True
        b['fixed_rank'] = 12
        model._counter = 7
        out = model(b)
        self.assertTrue(torch.isfinite(out['aux']))
        features = model._encode(b,[3,2])
        for rank in (4,8,12,16,20):
            transition,_ = model._transition(*features,fixed_rank=rank)
            self.assertTrue((torch.linalg.matrix_rank(transition)==rank).all())
        transition,_ = model._transition(*features)
        self.assertTrue((torch.linalg.matrix_rank(transition).sum(-1)==8*12).all())
        model.eval()
        self.assertFalse(torch.allclose(out['mean'],model({**b,'swap_partition':False})['mean']))

    def test_dense_gaussian(self):
        # 64 latent coordinates, all 256 masks, three factorization trees.
        dtype = torch.float64
        n, d = 8, 8
        mask = torch.tensor(list(itertools.product([False,True],repeat=n)))
        num = mask.size(0)
        def rand(*s):
            return torch.randn(*s, dtype=dtype)
        obs = Readout(torch.arange(n)[None].expand(num,n),
                      rand(1,1,n,1,d).expand(num,-1,-1,-1,-1),
                      rand(1,1,n,1), .5+torch.rand(1,1,n,1,dtype=dtype))
        values = rand(num,n,1)
        evidence = likelihood(obs,values,mask.unsqueeze(-1),n)
        for sizes in ([8],[8,2],[8,4,2]):
            edges = [(rand(1,1,i,d,d)*.08).requires_grad_() for i in sizes]
            tree, logz, conditional = tree_posterior(evidence,edges)
            actual = leaf_cross_covariance(tree,conditional)
            # Independent flat linear map from all standard normal noises
            # to leaves, with one residual noise block per child.
            transform = torch.eye(d,dtype=dtype)
            parents = 1
            for edge in reversed(edges):
                t = edge[0,0]
                children = t.size(0)
                source = transform.reshape(parents,d,-1).repeat_interleave(children//parents,0)
                noise = torch.linalg.cholesky(torch.eye(d,dtype=dtype)-t@t.mT)
                transform = torch.cat([(t@source).flatten(0,1), torch.block_diag(*noise)],1)
                parents = children
            prior = transform @ transform.T
            h = torch.block_diag(*obs.linear[0,0]) * mask[...,None]
            y = (values-obs.offset[0]).squeeze(-1)*mask
            v = torch.where(mask,obs.noise[0,0,:,0],1.)
            s = h @ prior @ h.mT + torch.diag_embed(v)
            gain = torch.linalg.solve(s,h @ prior).mT
            expected = prior-gain@h@prior
            mean = gain@y.unsqueeze(-1)
            logp = -.5*(torch.linalg.slogdet(s)[1]+(y*torch.linalg.solve(s,y.unsqueeze(-1)).squeeze(-1)).sum(1)
                         +mask.sum(1).to(dtype)*math.log(2*math.pi))
            tol = dict(atol=1e-8,rtol=1e-8)
            torch.testing.assert_close(logz[:,0],logp,**tol)
            torch.testing.assert_close(actual[:,0].transpose(2,3).reshape(num,n*d,n*d),
                                       expected,**tol)
            torch.testing.assert_close(tree[0][0][:,0].flatten(1,2),mean,**tol)
            tilt = rand(1,1,n,d,1)
            torch.testing.assert_close(_prior_shift(tilt,edges).flatten(),prior@tilt.flatten(),**tol)
            grad = torch.autograd.grad(logz.sum(),edges)
            ref = torch.autograd.grad(logp.sum(),edges)
            for g,r in zip(grad,ref):
                torch.testing.assert_close(g,r,**tol)


if __name__ == '__main__':
    unittest.main()
