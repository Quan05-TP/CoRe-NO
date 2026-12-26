"""Exploratory loss accounting after the registered H42 return. Read-only inputs."""
import numpy as np
import json,io,zipfile,csv
from pathlib import Path
from trial42 import evaluate as Q, receipt as R

CLOCKS=("fixed","time")
TAGS=("Native","Full","Combined","Caution","Select","Supported")
NAMES=("still_no_change","still_change","vary_no_change","vary_perp","vary_same")
PIN="9b6d08aff23e1a3138697c074e6ec8e57c0c2e14294ee7c4bcbf9ffc89b52320"
DIGEST="2ed2f79db4f3a1958c5a2ac0d84c328c122a8daae66073f1d9649dcd08d196ff"


def prepare(home,master):
    layout,y,doc,_,_=Q.unpack(master,DIGEST,PIN)
    with (home/"external42"/"readings.npy").open("rb")as f:
        b=f.read()
    assert R.sha(b)==Q.MASK
    x=Q.load(b)[layout.order]
    t=y[:,R.CORE].astype(float)
    assert x.shape==(18360,75)
    return layout,x,t,doc


def classify(x,y,p):
    # Split all errors into five disjoint contributions. On positive
    # dot products error may still increase because of magnitude.
    n=len(y)
    a=np.ptp(x,axis=1)>0.
    m=(y!=0.).any(1)
    z=(y*p).sum(1)>0.
    code=np.where(a,2+m.astype(int)*(1+z.astype(int)),m.astype(int))
    masks=np.arange(5)[:,None]==code[None]
    assert masks.sum()==n
    return masks


def report(home,master):
    layout,x,y,doc=prepare(home,master)
    folder=home/("job"+Q.CODE[:10])
    rows=[]
    rms=lambda z:np.linalg.norm(z,axis=1)/4.
    for (i,k,c),s in R.keys():
        if k!="OrderDense":continue
        info=doc["gpu"]["out"][s]
        assert R.read(folder/(s+".json"))==info
        d=R.read_forecast(folder/(s+".npz"),info)
        for tag in TAGS:
            v=d[tag][layout.order]
            for name,sl in layout.slices.items():
                p=v[sl]
                t=y[sl]
                base=rms(t)
                loss=rms(p-t)
                err=loss-base
                for label,ix in zip(NAMES,classify(x[sl],t,p)):
                    rows.append(dict(clock=c,slot=i,panel=name,rule=tag,subset=label,n=int(ix.sum()),
                         error=loss[ix].sum(),hold=base[ix].sum(),active=int((rms(p[ix])>0).sum()),
                         worse=int((err[ix]>0).sum()),excess=err[ix].sum(),
                         penalty=100.*err[ix].sum()/base.sum()))
        del d
    assert len(rows)==16*len(TAGS)*5*5
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()
