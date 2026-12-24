"""Compact paired errors and independent re-evaluation of the frozen trial."""
from pathlib import Path
import sys,json,csv
import numpy as np
from . import score_response as Q
B,A,R,K = Q.B,Q.A,Q.R,Q.K


def compact(output):
    out = {}
    for mode in B.MODES:
        for step in R.STEP:
            for view in A.LATENCY:
                name = f"{mode}_{step}_{view}"
                with np.load(output/(name+".npz"),allow_pickle=False)as x:
                    v = [x[k][...,0].mean((3,4)) for k in ("ordinary","pooled")]
                    r = x["response"][...,0]
                    c = [r[...,:2].mean((3,4)),r[...,3].mean(3),r[...,2].mean(3)]
                    out[name] = np.stack([*v,*c])
                    if view=="orbit":
                        # Include scale and lag terms to diagnose energy.
                        out[name+"_paths"] = np.stack([x[k][...,0].mean(1)for k in
                                                       ("response","power","cross")])
    np.savez_compressed(output/"paired.npz",**out)


def replay(output):
    with np.load(output/"paired.npz",allow_pickle=False) as z:
        rows,diagnostics = [],[]
        for mode in B.MODES:
            for step in R.STEP:
                for view in A.LATENCY:
                    name = f"{mode}_{step}_{view}"
                    tab = z[name]
                    tag = dict(mode=mode,budget=step,view=view)
                    if tab.shape!=(5,len(Q.ARMS),8,256):
                        raise ValueError("paired unit")
                    checks = Q.resample(list(tab))
                    rows.extend(dict(**tag,**v)for v in checks)
                    if view=="orbit":
                        diagnostics += analyze(tag,z[name+"_paths"])
    with (output/"test.csv").open()as f:
        ref = list(csv.DictReader(f))
    if len(rows)!=len(ref):
        raise ValueError("number of tests")
    for a,b in zip(rows,ref):
        for k,v in a.items():
            if isinstance(v,str):
                if b[k]!=v:
                    raise ArithmeticError("identity")
            elif not np.isclose(float(b[k]),v,rtol=1.e-9,atol=1.e-10):
                raise ArithmeticError("inference")
    target = output/"geometry.csv"
    if not target.exists():
        K.table(target,diagnostics)
    print("replayed",len(rows),len(diagnostics))


def analyze(tag,tab):
    # Conditional on this response cohort, the best single amplitude
    # is <y,f>/<f,f>. This is a post-hoc diagnosis, not a predictor.
    out = []
    for grid,ix in [("all",slice(None)),("96",slice(0,None,2)),("120",slice(1,None,2))]:
        for lag,t in [("all",slice(None)),("3",slice(0,1)),("7",slice(1,2))]:
            for width,u in [("pooled",slice(0,2)),("broad",slice(0,1)),
                            ("narrow",slice(1,2)),("interaction",slice(3,4))]:
                err,power,dot = tab[:,:,ix,t,u].mean((2,3,4))
                e = err[0]
                norm = power/e
                dot = dot/e
                if not np.allclose(err/e,1.+norm-2.*dot,rtol=1.e-9):
                    raise ArithmeticError("Pythagorean identity")
                for j,a in enumerate(Q.ARMS):
                    corr = dot[j]/max(norm[j],1.e-25)**.5
                    win = 100.*(1.-err[j]/e)
                    out.append(dict(**tag,grid=grid,lag=lag,width=width,arm=a,
                          gain=win,cosine=corr,normRatio=norm[j]**.5,
                          multiplier=dot[j]/max(norm[j],1.e-25),projection=100*corr**2,
                          amplitudePenalty=100*corr**2-win))
    return out


if __name__=="__main__":
    base = Path(sys.argv[1])
    if len(sys.argv)>2 and sys.argv[2]=="compact":
        compact(base)
    replay(base)
