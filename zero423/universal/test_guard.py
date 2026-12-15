"""CPU checks on generated arrays only. No checkpoints or target data."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from universal.guard import Guard
from universal.test_stress import setup


class TestGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    @torch.no_grad()
    def test_replay_and_chunks(self):
        for task in ('CH', 'AR', 'AA', 'AG'):
            with self.subTest(task=task):
                probe, x, q = setup(task)
                field = probe.model
                frozen = {k:t.clone() for k,t in field.weights.items()}
                ref = field.fields(x,q)
                g = Guard(field)
                out = g.fields(x,q)
                self.assertEqual(set(out), {'Unified','Blind','Direct','Anchor',
                                            'Clipped','Guarded','DriverGate'})
                for k in ('Unified','Blind','Direct','Anchor'):
                    torch.testing.assert_close(out[k], ref[k], atol=0., rtol=0.)
                status = g.monitor(x)
                self.assertEqual(set(status), {'driver','innovation','gate'})
                perm = [1,0]
                reduced = g.monitor(x[perm])
                for k, v in status.items():
                    self.assertEqual(v.shape,(len(x),))
                    torch.testing.assert_close(v[perm], reduced[k], atol=0., rtol=0.)
                sliced = g.fields(x,q[:, ::3])
                for name, value in out.items():
                    torch.testing.assert_close(value[:, ::3],sliced[name],rtol=2.e-4,atol=2.e-5)
                torch.testing.assert_close(field.weights,frozen,atol=0.,rtol=0.)

    @torch.no_grad()
    def test_support_axes_and_fallback(self):
        for task in ('CH','AR'):
            with self.subTest(task=task):
                probe, x, q = setup(task)
                g = Guard(probe.model)
                net = g.model.nets['Correction']
                tr = torch.from_numpy(g.tr.observations(slice(None)))
                peaks = ((tr[:,net.ids,-1]-net.held)/net.rms).abs().amax(1)
                torch.testing.assert_close(g.reference, torch.quantile(peaks,.99).clamp_min(1.))
                # A supported driver, an unsupported driver with no innovations
                # and a supported driver with an unsupported reading.
                x[1,0,3] = g.hi[0,3]+g.span[0,3]
                x[:,net.ids,-1] = torch.cat([net.expected(row) for row in x.split(1)])
                x[2,net.ids[0],-1] += 3.*g.reference*net.rms[0]
                status = g.monitor(x)
                torch.testing.assert_close(status['gate'], torch.tensor([1.,0.,0.]))
                torch.testing.assert_close(status['innovation'], torch.tensor([0.,0.,3.]))
                torch.testing.assert_close(status['driver'][[0,2]],torch.zeros(2))
                self.assertGreater(status['driver'][1].item(),.25)
                out = g.fields(x,q)
                torch.testing.assert_close(out['Guarded'][0],out['Clipped'][0],rtol=0,atol=0)
                torch.testing.assert_close(out['Guarded'][1:],out['Direct'][1:],rtol=0,atol=0)
                torch.testing.assert_close(out['DriverGate'][1],out['Direct'][1],rtol=0,atol=0)
                torch.testing.assert_close(out['DriverGate'][2],out['Clipped'][2],rtol=0,atol=0)

    @torch.no_grad()
    def test_transition(self):
        probe,x,q = setup('CH')
        g = Guard(probe.model)
        net = g.model.nets['Correction']
        x[0,0,3] = g.hi[0,3]+g.tol[0,3]+.125*g.span[0,3]
        x[:,net.ids,-1] = torch.cat([net.expected(row) for row in x.split(1)])
        x[1,net.ids[-1],-1] -= 1.5*g.reference*net.rms[-1]
        status = g.monitor(x)
        torch.testing.assert_close(status['gate'],torch.tensor([.5,.5,1.]))
        out = g.fields(x,q)
        torch.testing.assert_close(out['Guarded'][:2],.5*(out['Clipped']+out['Direct'])[:2])

    def test_physical_units_and_symmetry(self):
        sd = torch.tensor([.01, 20., 1., 1.])
        mu = torch.tensor([10., -5., 0., 0.])
        direct = torch.tensor([-1., 2., -3., 4.])
        anchor = direct + torch.tensor([.1,-.1,3.,-2.])
        for s in (-1.,1.):
            y = Guard._clip(direct+s*8.,direct,anchor)
            radius = torch.minimum(sd, .25*sd+((direct-anchor)*sd).abs())
            torch.testing.assert_close(mu+y*sd,mu+direct*sd+s*radius)
            near = direct+s*.1
            torch.testing.assert_close(Guard._clip(near,direct,anchor),near,rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
