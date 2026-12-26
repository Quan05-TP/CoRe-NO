"""Full-size synthetic-only scoring and two-way bootstrap audit."""
import numpy as np
from . import mock as M,scoring as S,report as T,bootstrap as B,protocol as A,records as R


def run():
    tables=M.exercise()
    results,status=T.tables(tables.index,tables.blocks)
    assert len(results["paired"])==10*S.H and len(results["decision"])==50
    assert len(results["calibration"])==S.V*S.P*16
    assert len(results["units"])==56 and len(results["leave"])==168
    assert not any(r["stable"]for r in results["decision"]if not r["replicated"])
    assert len(results["envelopes"])==140 and len(results["seed_risk"])==80*S.H
    assert np.isnan(B.divide(1.,0.))
    # Audit resampling by explicitly indexing an expanded multiset.
    j=1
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
    # Independent resampling implementation for both thermal planes.
    gen=np.random.default_rng(A.BSS)
    seeds=B.draw(gen,8)
    sw=B.draw(gen,4)
    tw=B.draw(gen,12)
    vs=[]
    for k,counts in enumerate([sw,tw,tw]):
        lo,hi=tables.index.starts[k:k+2]
        a=tables.blocks["cluster"][0,:,:,lo:hi]
        mat=np.einsum("ui,uj,ihj->uh",seeds,counts,a,optimize=True)
        t=mat/mat[:,S.HOLD,None]
        vs.append(t)
    comp=vs[0]*.5+(vs[1]+vs[2])*.25
    leaders=[v[:,B.IDS["practical"]].min(1)for v in vs]
    g=B.gain(comp[:,S.MAIN],.5*leaders[0]+.25*(leaders[1]+leaders[2]))
    r,=[r for r in results["envelopes"]if r["clock"]=="fixed"and r["pool"]=="practical"
        and r["rule"]=="perPanel"and r["panel"]=="Combined"]
    np.testing.assert_allclose(np.percentile(g,[2.5,97.5]),[r["lo"],r["hi"]],atol=1.e-10)
    if S.C.PROTOCOL!="UNRELEASED":assert R.pin(A.manifest())==S.C.PROTOCOL
    print("Checked synthetic readers, layouts, decisions and cluster replicates",flush=True)


if __name__=="__main__":run()
