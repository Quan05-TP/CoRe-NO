"""Pre-unblinding H21 compatibility entry point.

Feed the same H21 target values in C-contiguous storage to the frozen
gather function. An advanced integer column index produces an F-order
target. A stacked zero prediction subtracted from this array produces
a C-order residual. On NumPy the last-bit outputs of the mean reduction
can differ, though the arrays contain identical values after squaring.
Keep the strict bitwise Hold check and all original scoring code.
"""
import sys
from pathlib import Path
import numpy as np
from ..h21 import tournament as T
from ..h21.tournament import (evidence,gather,P,compress,table,acquisition,
                     ROUTES,CHECKS,fit,D,E,report)

def target(Y):
    a=Y[:,P.CENTER]
    b=np.ascontiguousarray(a)
    np.testing.assert_array_equal(a,b)
    return b

def score(root,pin,out,work):
    X,Y,groups,choice,g,names=evidence(root,pin,out,work)
    out.mkdir(parents=True,exist_ok=True)
    loss,diff,times,analytic=gather(root,names,choice,target(Y),groups)
    costs=compress(loss,diff,groups)
    table(out/"runtime.csv",times)
    table(out/"closed.csv",analytic)
    table(out/"acquire.csv",acquisition(loss,groups,names,choice,g))
    del loss,diff
    path=out/"cluster.npz"
    if path.exists():raise FileExistsError(path)
    np.savez_compressed(path,**costs,names=names,routes=ROUTES,checkpoints=CHECKS,
                        seeds=fit.SEEDS,hash=pin)
    D.dump(out/"design.json",dict(hash=pin,nominee=names[0],sha=E.digest(path),
           panels={k:list(a.shape)for k,a in groups.items()},axes=["budget","design","reader",
           "seed","cluster"],budgets=CHECKS,designs=ROUTES,readers=names,seeds=fit.SEEDS))
    main=report(costs,names,out)
    for k,v in main.items():
        print(k,[round(v[q]["estimate"],5)for q in (*P.NAMES,"macro")],v["passes"],flush=True)
    print("broad win",all(main[b+"_"+j]["passes"]for b in CHECKS for j in ("pilot","expanded")))


def check():
    # Verify against a synthetic H21-shaped instance. No curator IO.
    n=1698
    r=np.random.default_rng(412342)
    y=r.standard_normal((n,500)).astype("<f4").astype("f8")
    z=np.zeros((3,n,16))
    rms=T.R.rms
    old=y[:,P.CENTER]
    a=rms(old)
    b=rms(z-old)
    delta=np.max(np.abs(b-a))
    np.testing.assert_allclose(a,b[0],rtol=1.e-14,atol=0.)
    c=target(y)
    np.testing.assert_array_equal(rms(z-c),np.broadcast_to(rms(c),(3,n)))
    np.testing.assert_array_equal(rms(z.copy()+1.-old),rms(z.copy()+1.-c))
    print("maximum difference on synthetic Hold",delta,"contiguous result exact")

if __name__=="__main__":
    check()
    if len(sys.argv)>1:
        score(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
