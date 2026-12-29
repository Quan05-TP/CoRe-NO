import unittest,torch
from .spectrum import blurred,matched
from .simulation import chunk


class TestScaleSource(unittest.TestCase):
    def test_preservation(self):
        a=torch.randn((3,11,32,32),dtype=torch.float32,generator=torch.Generator().manual_seed(92339))
        b=blurred(a,torch.tensor([0.,2.,4.]))
        torch.testing.assert_close(a[0],b[0])
        torch.testing.assert_close(a.mean((-2,-1)),b.mean((-2,-1)))
        self.assertTrue((b[1:].square().mean((-2,-1))<a[1:].square().mean((-2,-1))).all())
        torch.testing.assert_close(blurred(-a,torch.ones(3)),-blurred(a,torch.ones(3)))

    def test_paired(self):
        before=chunk(0,10,0,count=2,device="cpu")
        after=chunk(0,10,0,count=2,device="cpu",transform=matched)
        self.assertTrue(torch.equal(before,after[:,0]))
        self.assertTrue(torch.equal(before[:,75:77],after[:,1,75:77]))
        self.assertGreater(float((after[:,0,:75]-after[:,1,:75]).square().mean()),0.)
        self.assertGreater(float((after[:,0,77:]-after[:,1,77:]).square().mean()),0.)
