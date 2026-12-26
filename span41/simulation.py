"""End-to-end scoring dry run with fake fields and real layout only."""
import time
from pathlib import Path
import numpy as np
from . import layout as L,measure as M,protocol as A,receipt as R,evaluate as Q


def reference(rng,signal,truth):
    # Cases with zero outcomes, zero forecasts, ties and sign errors.
    n=len(signal)
    y=signal[:,R.CORE].astype(float)
    base=rng.normal(size=y.shape)*.55+y*.6
    base[:21]=0.
    shifted=np.roll(base,1,1)
    evidence=rng.uniform(size=(n,14))
    params=rng.uniform(size=(n,18))
    posterior=rng.uniform(size=(n,19))
    evidence[:31]=0.
    for j in (0,9):
        params[:,j:j+4]=.72
        params[::8,j:j+5]=0.
        params[:,j+8]*=.4
    certificate=rng.uniform(size=(n,11))
    certificate[:,:4]=.81
    certificate[:,8]*=.4
    certificate[:,10]+=1.
    certificate[::3,:8]=0.
    checks=rng.normal(size=(n,36))
    reveal=rng.normal(size=(n,32))
    fit=rng.uniform(size=(n,18))
    for j in (0,9):fit[:,j+1]=np.maximum(fit[:,j],fit[:,j+1])
    def source(k):
        d={tag:base for tag in A.columns(k)}
        d["Posterior"]=posterior
        d["Evidence"]=evidence
        d["Scale"]=params
        d["Supported"]=base*certificate[:,:1]
        d["Certificate"]=certificate
        d["Confidence"]=rng.uniform(size=(n,A.SIZES["Confidence"]))
        d["Select"]=base*(d["Confidence"][:,:1]>.39)
        d["Caution"]=base*d["Confidence"][:,1:2]
        if k=="Free":
            d["Reveal"]=reveal
            d["Fit"]=fit
            d["Checks"]=checks
        if k in A.MODELS:
            d["Strip"]=signal
            d["Native"]=y
        if k!="Free":d["Replace"]=shifted
        d["Verify"]=base*evidence[:,6:7]
        d["Robust"]=base*evidence[:,10:11]
        d["Margin"]=base*params[:,:1]
        d["Hard"]=base*params[:,9:10]
        return d
    cpu={k:shifted for k in A.LOCAL}
    cpu["Hold"]=np.zeros_like(base)
    cpu["Trace"]=truth[:,R.CORE].astype(float)*.5
    return source,cpu


def run(labels,order,archive=None):
    assert M.test()
    start=time.perf_counter()
    layout=L.Layout(labels,order)
    assert layout.test(labels)==161
    rng=np.random.default_rng(411211)
    y=rng.normal(size=(A.RECORDS,160)).astype(np.float32)
    y[::11]=0.
    y[:308]*=1.e-8
    y[-160:]*=135.
    p=(y*.71+rng.normal(size=y.shape)*.32).astype(np.float32)
    p[::31]=0.
    source,cpu=reference(rng,p[order],y[order])
    t=Q.Tables(layout,y)
    # Distinct slot and clock scaling checks canonical order after reduction.
    for j,item in enumerate(A.files()):
        i,k,b=item
        data=source(k)
        if b!="static":
            factor=1.+.04*i+.03*A.CLOCKS.index(b)
            data["Strip"]=(data["Strip"]*factor).astype(np.float32)
            data["Native"]=data["Strip"][:,R.CORE].astype(float)
            if k=="March":data["Contrast"]=cpu["Trace"]
        t.process(item,data)
        if j%96==0:print("dry",j,round(time.perf_counter()-start,2),flush=True)
    blocks=t.finalize(cpu)
    assert len(t.done)==16*len(A.TRAINED)+len(A.STATIC)
    h=layout.group(M.rms(y[:,R.CORE]))
    np.testing.assert_allclose(blocks["static"][A.STATIC.index("Trace")],h*.5)
    for ib,b in enumerate(A.CLOCKS):
        for i in range(8):
            key=A.TRAINED.index("Chart.Native")
            q=(p*(1.+.04*i+.03*ib)).astype(np.float32)
            err=M.rms(y[:,R.CORE].astype(float)-q[:,R.CORE])
            np.testing.assert_allclose(blocks["trained"][ib,i,key],layout.group(err))
            np.testing.assert_allclose(blocks["trained"][ib,i,A.TRAINED.index("March.Contrast")],h*.5)
    if archive is not None:
        a,b=Q.export(archive,blocks,layout,dict(synthetic=True))
        header,d=Q.fetch(archive,b,layout)
        assert header["synthetic"] and R.pin(header)==a
        for k in d:np.testing.assert_equal(d[k],blocks[k])
        print("archive",b,archive.stat().st_size,flush=True)
    print("verified",len(t.done),len(layout.extra),round(time.perf_counter()-start,2),flush=True)
    return blocks
