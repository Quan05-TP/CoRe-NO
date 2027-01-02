"""Measure timing inference and recovery error using independent calibration subsets."""
import sys,math,time
from pathlib import Path
import numpy as np
import torch
from stage import put,sha
from spectral import extract,load_angles,spec,calibrate,normalize,gram,inverse,Resolver,tick,score,check
from reliability import calibrate as adjust,drift,ambiguity,bands

def fit(home,task,n,rho,mode):
    p=home/'preview'/task
    x=extract(p,'pressure',2304)
    y=extract(p,'signal',2304)
    theta=load_angles(home,task,x,y)
    Y=spec(y,n)
    z=x.flatten(1)
    M,filt=calibrate(theta,z[:1536],Y[:1536],n,6)
    A,bias,w,res=normalize(M,z[1536:2048],Y[1536:2048],n,mode)
    del M
    T=gram(A)
    P=inverse(A,T,rho)
    assert check(A,P,rho)<.001
    return Resolver(A,P,bias,w),Y[2048:],z[2048:]

def evaluate(op,X,Y,kind,slot,family,l1=.015):
    ids=torch.arange(len(X),device=X.device)
    pert,tt,gg=drift(Y,ids,kind)
    def solve(u):
        return next(op.iteration(op.data(u),(12,),l1))[1]
    original=solve(pert)
    init=score(original,X)
    print('original',kind,family,round(init,5),flush=True)
    rows=[]
    for s in (.00005,.003,.15,5.,100.):
        t=tick()
        vals=[]
        for batch in pert.split(24):
            vals.append(adjust(op,batch,cycles=4,family=family,strength=s))
        corrected,pt,pg=[torch.cat(a,0)for a in zip(*vals)]
        pred=solve(corrected)
        row=dict(slot=slot,family=family,kind=kind,s=s,base=init,
          error=score(pred,X),est=float(pt.square().mean().sqrt()),
          delay=float((pt-tt).square().mean().sqrt()),gain=float((pg-gg).square().mean().sqrt()),
          seconds=tick()-t)
        rows.append(row)
        print('result',family,kind,s,*[round(row[k],6)for k in ('error','est','delay','gain','seconds')],flush=True)
    return rows

@torch.no_grad()
def main(root,slot):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    n=256
    task='sv' if slot<4 else 'sm'
    family=['sector','all','hybrid','all'][slot%4]
    rho=.04 if slot%4!=3 else .005
    op,Y,X=fit(root.parent,task,n,rho,0)
    allrows=[]
    for name in ('clean','sector2','smooth2','independent2','smooth5'):
        rows=evaluate(op,X,Y,name,slot,family)
        allrows.extend(rows)
    put(root/f'r{slot}.json',dict(task=task,slot=slot,rho=rho,family=family,rows=allrows))
    print('done',task,slot,rho,family,flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
