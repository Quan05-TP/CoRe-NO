import unittest,torch
from .frontier_source import generate
from .aperture_source import WIDTH,choose


class Archive(unittest.TestCase):
    def test_packets(self):
        x=generate(0,1,"cpu",n=2,repeats=3,blocks=8)
        assert x.shape==(144,WIDTH)and torch.isfinite(x).all()
        assert (x[:,-16:].abs().sum(-1)>0.).any()
        a=choose(x,torch.zeros(len(x),dtype=torch.long))
        b=choose(x,torch.full((len(x),),5))
        assert a.shape==b.shape==(144,77)
        torch.testing.assert_close(a[:,:27],b[:,:27])
        torch.testing.assert_close(a[:,-1],b[:,-1])
        assert (a[:,-1]>0.).all()and (a[:,75]+5==b[:,75]).all()
