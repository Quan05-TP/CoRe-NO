"""Verification of checkpoint-specific isolation tests on the sealed runs."""
import numpy as np


def diagnostic(checks):
    assert len(checks)==3
    out={}
    for name in ("tf_mixed","tf_same","tf_layout","fp32_layout","fp32","fp64"):
        a=np.array([row[name]for row in checks]).reshape(3,-1,2)
        assert np.isfinite(a).all()and (a>=0).all()
        if name=="fp32":
            assert not a[:,:2,1].any()
        if name=="fp64":
            assert not a[:,:,1].any()
        out[name+"_max"]=float(a[...,0].max())
        out[name+"_count"]=int(a[...,1].sum())
    return out
