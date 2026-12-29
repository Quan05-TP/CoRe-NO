import unittest
import torch
from . import origin_audit as audit
from .origin import Origin
from .test_disjoint import measurements


class AuditTests(unittest.TestCase):
    @torch.no_grad()
    def test_accounting(self):
        p, y = measurements()
        net = Origin("Origin").eval()
        for packet in (p, torch.cat((0.*p[:, :75], p[:, 75:]), 1)):
            decoded = audit.extract(net, packet)
            pred = net(packet)
            self.assertEqual(decoded.shape, (len(y), audit.WIDTH))
            values = audit.describe(y.double(), decoded.double(), pred.double())
            self.assertTrue(torch.isfinite(values).all())
            x = dict(zip(audit.KEYS+audit.RATES+("signal",), values.T))
            torch.testing.assert_close(x["retained_error"]+x["suppressed_signal"], x["actual"])
            torch.testing.assert_close(x["suppressed_signal"]+x["retained_signal"], x["signal"])
            torch.testing.assert_close(x["initial"]-x["actual"], x["improved"])
            self.assertTrue((x["predicted_gain"] > -1.e-4).all())
