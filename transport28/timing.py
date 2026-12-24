"""Retrospective analysis of physical covariance alternatives.

Build a development panel from old records, native and contracted clocks.
Do not fit parameters on any of the upcoming challenge inputs.
"""
from pathlib import Path
import numpy as np
import json,sys
from . import spectra as K
from response26 import retrospective as R


def sample(src,dev,archive,history,clock,mode):
    cases=K.controls(mode,src,dev)
    named={}
    for k in ("OldLayer","OldGauss","OldDedalus"):
        x,y=cases[k]
        if k=="OldDedalus":
            for i in range(4):
                named["Age"+str(i)]=(x[i::4],y[i::4])
        else:
            named[k]=x,y
    for k in ("pressure","maze","ocean","heating"):
        named[k]=cases[k]
    idx=K.I.arrays()[mode]
    with np.load(archive,allow_pickle=False)as t:
        for k in K.I.FAMILIES:
            rows=t["design_"+k+"_"+mode].reshape(-1,235)
            named[k]=rows[::4,:75],rows[::4,75+K.I.CORE]
    with np.load(history,allow_pickle=False)as t:
        x=t["v"][256:1096]
        named["Plate"]=x[:,idx],x[:,-16:]
    with np.load(clock,allow_pickle=False)as t:
        for j,d in enumerate(t["rows"]):
            named[f"s{j}"]=d[:,idx],d[:,-160+K.I.CORE]
    return named


def observables(x,bank):
    data=[K.evaluate(x,bank[i:i+32]) for i in range(0,len(bank),32)]
    return [np.concatenate(t,axis=1) for t in zip(*data)]


def screen(cases,bank,path):
    from scipy.special import softmax
    results={}
    for k,(x,y) in cases.items():
        e,u,p=observables(x,bank)
        rms=lambda q:np.linalg.norm(q,axis=-1).mean(axis=0)
        score=lambda f:100.*(1.-rms(y-f)/rms(y))
        risk=100.*(1.-rms(p-y[:,None])/rms(y))
        ix=risk.argmax()
        options=[]
        for a,b in ((.35,0.),(.07,0.),(.24,2.),(0.,0.)):
            w=softmax(a*e-b*np.log(.01+u),axis=1)
            f=np.einsum("nmk,nm->nk",p,w)
            options.append(score(f))
        results[k]=dict(weighted=options,skill=risk.tolist(),
                        quantiles=np.percentile(e.max(1),[10,50,90]).tolist())
        print(k,round(risk[ix],2),bank[ix][0],np.round(options,2).tolist(),flush=True)
    path.write_text(json.dumps(dict(results=results,labels=[v[0] for v in bank])))
