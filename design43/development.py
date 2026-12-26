"""Descriptive, in-simulator validation only. No held responses."""
from pathlib import Path
import csv
import numpy as np
import torch
from . import waves as W,transport as T,sense as S,audit


def relative(y,p):
    mag=lambda z:np.linalg.norm(z,axis=1)
    return [mag(y-p).mean()/mag(y).mean(), np.linalg.norm(y-p)/np.linalg.norm(y)]


def screen(base,bank,out,device="cuda"):
    torch.set_num_threads(2)
    cases,m=W.load(base,1)
    assert audit.check(bank,cases)
    methods=('Full','Original','Inner','Spread','Pooled','Volume','Uniform',
             'Within','Between','Prior')
    lines=[]
    for k,t,r in ((6,4.,.65),(12,10.,.65),(12,5.,.65),(16,6.,.45),(16,4.,.85),(24,5.,.8)):
        e=S.Engine(bank,k=k,t=t,rate=r,device=device)
        for name in methods:
            forced=None
            if name=="Pooled":forced=np.tile(S.pooled(bank),(len(cases),1))
            if name=="Uniform":forced=np.random.default_rng(43333).random((len(cases),288)).argsort(1)[:,:8]
            a,z=e.evaluate(cases[:,:355],name,design=forced)
            y=cases[:,355:].astype(float)
            for j in range(6):
                ix=m[:,0]*3+m[:,1]==j
                mean,g=relative(y[ix],a[ix,16:32])
                before,g0=relative(y[ix],a[ix,:16])
                lines.append(dict(k=k,temperature=t,rate=r,policy=name,panel=j,
                                  n=int(ix.sum()),mean=mean,rms=g,mean67=before,rms67=g0,
                                  sites=20+bank.inst.new[z[ix]].sum(1).mean()))
        print(k,t,r,len(lines),flush=True)
    with out.open("x",newline="")as fd:
        t=csv.DictWriter(fd,fieldnames=list(lines[0]),lineterminator="\n")
        t.writeheader()
        t.writerows(lines)
