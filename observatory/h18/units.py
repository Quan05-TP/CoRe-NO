"""Unit and scale diagnostic using historical data and numerical fit folds only."""
from pathlib import Path
import numpy as np
import sys,json
from ..h17 import stock,archive
from ..h15.ranges import read,write

def inputs(root,name):
    for src in stock.E.ORIGINAL:
        t=read(root/"train"/(src+".npz"))
        yield src,t[name],t["y"]
def history(root,name):
    for title,x in read(root/"development"/(name+".npz")).items():
        yield title,x[:,:75],x[:,75:]
def rms(x):return (np.mean(x*x,axis=1))**.5
def describe(x,y):
    return dict(std=x.std(1),offset=x.mean(1),pilot=rms(x[:,:8]-x[:,8:16]),answer=rms(y))
def features(x,style):
    u=x[:,:8]
    delta=u-x[:,8:16]
    p=np.stack([rms(delta),x.std(1),np.abs(x.mean(1)),rms(u[...,:4]-u[...,4:]),
                rms(u[:,::2]-u[:,1::2]),rms(delta[:,:4]),rms(delta[:,4:])],1)
    q=np.log(np.maximum(p,1.e-8))
    v=q[:,[0,3,4,5,6]]-q[:,1:2]
    if style=="dimensional":v=np.column_stack([v,q[:,:3]])
    return np.column_stack([np.ones(len(x)),v,v*v,np.tanh(v)])
def report(root):
    out={}
    for name in stock.PLANS:
        train=list(inputs(root,name))
        cases=list(history(root,name))
        x=np.vstack([d for k,d,y in train]).astype(float)
        y=np.vstack([y for k,d,y in train]).astype(float)
        changes=rms(y)
        base=rms(x[:,:8]-x[:,8:16])
        target=np.log((changes+1.e-7)/(base+1.e-7)).clip(-2.,2.)
        z={}
        for style in ("relative","dimensional"):
            f=features(x,style)
            beta=np.linalg.solve(f.T@f+np.eye(f.shape[1])*9.,f.T@target)
            for label,input_,truth in cases:
                a=input_.astype(float)
                b=truth.astype(float)
                p=describe(a,b)
                records=z.setdefault(label,{"medians":{k:float(np.median(v))for k,v in p.items()},
                    "ratio":float(np.median(p["answer"]/(1.e-12+p["pilot"]))),
                    "near_quiet":float(np.mean(p["pilot"]<.1*p["answer"]))})
                values={}
                for key,x1 in (("native",a),("units",10.*a),("affine",2.*a+3.)):
                    f=features(x1,style)
                    estimate=(f@beta).clip(-1.6,1.6)
                    # Return to original units before comparing the forecast of the response norm.
                    v=(p["pilot"]+1.e-7)*np.exp(estimate)
                    values[key]=float(np.abs(v-p["answer"]).mean()/np.mean(p["answer"]))
                records[style]=values
        out[name]=z
    return out
if __name__=="__main__":
    d=report(Path(sys.argv[1]))
    write(Path(sys.argv[2]),d)
    for k,m in d.items():
        for n,z in m.items():
            print(k,n,*[round(a,4)for a in (z["ratio"],z["near_quiet"],z["relative"]["native"],
                  *z["dimensional"].values())])
