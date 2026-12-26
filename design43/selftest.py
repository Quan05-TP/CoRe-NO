"""Full-size synthetic-only scoring and two-way bootstrap audit."""
import numpy as np
from . import mock as M,scoring as S,report as T,bootstrap as B,protocol as A,records as R


def run():
    tables=M.exercise()
    results,status=T.tables(tables.index,tables.blocks)
    assert len(results["paired"])==4446 and len(results["decision"])==190
    assert len(results["calibration"])==1456
    assert len(results["units"])==3882 and len(results["leave"])==11634
    assert not any(r["stable"]for r in results["decision"]if not r["replicated"])
    assert len(results["envelopes"])==500 and len(results["seed_risk"])==35568
    assert np.isnan(B.divide(1.,0.))
    # Audit resampling by explicitly indexing an expanded multiset.
    j=3
    a,b=tables.index.starts[j:j+2]
    x=tables.blocks["cluster"][1,:,:,a:b]
    rng=np.random.default_rng(144)
    seeds=B.draw(rng,8)
    groups=B.draw(rng,A.GROUPS[j])
    y=B.sample(x,seeds,groups)
    for i in (0,15,A.DRAWS-1):
        u=np.repeat(np.arange(8),seeds[i])
        v=np.repeat(np.arange(x.shape[2]),groups[i])
        z=x[u][:,:,v].sum((0,2))
        np.testing.assert_allclose(z/z[S.HOLD],y[B.FIRST+i],rtol=1.e-12)
    np.testing.assert_equal(S.regret(np.arange(10*5).reshape(10,5),np.zeros((10,5),int))[6],0.)
    assert R.pin(A.manifest())==S.C.PROTOCOL
    print("Checked synthetic readers, layouts, decisions and cluster replicates",flush=True)


if __name__=="__main__":run()
