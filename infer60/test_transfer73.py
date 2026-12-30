"""Tests with counterfactual swaps, disjoint addresses and nuisance transforms."""
import sys
from pathlib import Path
import numpy as np
import torch
from . import routing73 as r, physical73 as p, gain73 as learn
from . import build73 as build,measure73 as m
from .panel73 import check
from .registry import TICKS,ar


def windows():
    # Simulate an unsampled field with labels equal to time.
    y=np.arange(512,dtype="f")[:,None,None]
    z=np.broadcast_to(y,(512,279,365))
    for g in m.GAPS:
        for i,j in m.centers(279,365):
            d=m.capture(z,(i,j),g)
            assert d["pilot"].shape==(61,27)and d["answer"].shape==(61,16)
            assert np.all(d["answer"]==1.) and d["history"].max()<d["pilot"].min()
        known=m.grid.source_book("Cavity",g)[0]
        assert len(known)==(5840 if g==14 else 4464)
        for a in range(6):
            wid=p.design(g)[a]
            ii,jj,u=p.diff(wid,torch.device("cpu"))
            used=np.flatnonzero(np.max(abs(u[:p.P]),axis=0)>0.)
            assert int(ii[used].max())<27 and int(jj[used].max())<27


def change(z,mask):
    return torch.where(mask[None].to(z)==0.,z*0.+1.7,z)


def masked():
    for name in learn.HEADS:
        net=learn.Gain(name)
        keep=torch.cat((net.keep,net.use.repeat_interleave(16)))
        x=torch.randn((17,r.INPUT))
        y=change(x,keep)
        with torch.no_grad():torch.testing.assert_close(net(x)[0],net(y)[0])
        sample=torch.randn((128,r.INPUT+16))
        loss=learn.learn(net,sample)
        loss.backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
    for name in learn.RULES:
        net=learn.Experiment(name)
        x=torch.randn((17,6,r.QINPUT))
        idx=torch.tensor([5,1,3,2,0,4])
        y=change(x,net.visible)
        with torch.no_grad():
            torch.testing.assert_close(net(x)[0],net(y)[0])
            torch.testing.assert_close(net(x)[0][:,idx],net(x[:,idx])[0])
        loss=learn.decide(net,torch.randn((128,r.QINPUT*6+6)))
        loss.backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())


def exact(g):
    p0=p.bank(g,-1,"cpu")
    ix=np.array([0,17,27,68,101,148,169,173,181,210,341])
    for a in range(6):
        book=p.bank(g,a,"cpu")
        torch.testing.assert_close(book.share,p0.full[:,:16,:16])
        c=book.full.numpy()[ix]
        for s in range(len(c)):
            z=c[s]
            y=z[-16:,-16:]
            x=z[:-16,:-16]
            f=z[-16:,:-16]
            op=np.linalg.solve(x,f.T)
            direct=np.trace(y-f@op)/16.
            np.testing.assert_allclose(direct,book.left[ix[s]].item(),atol=2.e-8)
            # Eliminate the pilot, then eliminate only the new contrasts.
            s0=book.future[ix[s]].numpy()
            l=s0[-16:,:-16]
            r0=s0[-16:,-16:]-l@np.linalg.solve(s0[:-16,:-16],l.T)
            np.testing.assert_allclose(np.trace(r0)/16.,direct,atol=2.e-8)


if __name__=="__main__":
    torch.manual_seed(731001)
    torch.set_num_threads(1)
    windows()
    masked()
    print("masks and invariants passed",flush=True)
    for g in m.GAPS:
        check(g,"cpu")
        exact(g)
    print("passed",flush=True)
