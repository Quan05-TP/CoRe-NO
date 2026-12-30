"""Synthetic address, price, causality and duplicate-read checks for H67."""
import numpy as np
from . import grid67 as A, slice67 as B


def verify():
    expected=dict(Sphere=6840,Channel=936,Wake=864,Accretion=738,Source=720)
    for p,g in A.plans():
        assert A.tally(p)==expected[p]
        m,n,q=A.SIZE[p]
        # One reversible integer address per time-space sample.
        assert m*n*q<2**24
        a=np.arange(m*n*q,dtype="f").reshape(m,n,q)
        sample=B.capture(a,p,g)
        def recover(v):
            t,x,y=np.unravel_index(v.astype(int),a.shape)
            return np.stack([x,y,t],-1)
        for i,center in enumerate(A.centers(p)):
            lo=i*len(A.GRID[p][2])
            block=slice(lo,lo+len(A.GRID[p][2]))
            obs,core=A.queries(p,g,center)
            pub=sample["pilot"][block]
            extra=sample["extra"][block]
            np.testing.assert_array_equal(recover(pub),obs[:,0,:27])
            np.testing.assert_array_equal(recover(extra),obs[:,:,27:])
            np.testing.assert_array_equal(sample["answer"][block],np.full((len(pub),16),n*q))
            if p in A.HISTORY:
                h=sample["history"][i]
                assert len(h)==len(set(h))==A.prices(p,g)["unique_history"]
                union,x,y=A.source_book(p,g)
                xyz=recover(h)
                assert np.max(np.abs(xyz[:,:2]-np.array(center)+.5),axis=1).min()>=g+1.5
                assert xyz[:,2].max()<obs[...,2].min()
                for j in range(A.PROXIES):
                    step,r=A.CAL[j//8],A.SHIFTS[j%8]
                    base=np.array([center[0]+(r if p!="Sphere"else 0),
                                   center[1]+(r if p=="Sphere"else 0),step])
                    np.testing.assert_array_equal(recover(h[x[j]]),base+A.layout(p,g))
                    np.testing.assert_array_equal(recover(h[y[j]]).reshape(-1,3),base+A.TARGET)
            else:assert "history"not in sample
        print(p,g,A.tally(p),A.prices(p,g),flush=True)
        del a
    print("grid isolation passed")


if __name__=="__main__":verify()
