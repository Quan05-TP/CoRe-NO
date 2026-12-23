"""First 60 groups in sorted source list for development, last 20 validation."""
from pathlib import Path
import sys
import numpy as np
from . import spectral_design as m
from ..h15.ranges import write

def trial(root,k):
    s,x,y=m.b.rows(root,m.register(root),k)
    tr,vl=slice(None,m.SPLIT),slice(m.SPLIT,None)
    xt,yt=m.moments(s,x,y,"Conditional")
    X,Y=xt[vl],yt[vl]
    alternatives={}
    def judge(cov,policy="Trace"):
        I=m.greedy(cov,policy=policy)
        fit,u=m.regression(cov,I)
        pred=X[:,:,I]@fit
        risk=m.captured(pred,Y)
        ys=Y.reshape(len(Y),-1,m.LEADS,m.N)
        hy=pred.reshape(ys.shape)
        lead=m.captured(hy.transpose(0,2,1,3),ys.transpose(0,2,1,3))
        return dict(rho=cov[-1],mean=risk.mean(),skill=risk.tolist(),by_lead=lead.mean(0).tolist(),
                    forecast=u.mean(),action=I.tolist())
    for kind in ("Conditional","Diagonal","Naive","Persistence"):
        a,c=m.moments(s[tr],x[tr],y[tr],kind)
        for rho in ("Auto",0.,1.):
            cov=m.estimate(a,c,rho)
            label=kind+"/"+str(rho)
            alternatives[label]=judge(cov)
            if kind=="Conditional"and rho=="Auto":
                for pol in ("Last","Magnitude","Joint","Static","Uniform","Random","Standard"):
                    alternatives[kind+"/"+pol]=judge(cov,pol)
    print(k," ".join("%s=%+.2f"%(r,100*e["mean"])for r,e in alternatives.items()),flush=True)
    return alternatives

def main(root,dest):
    report={k:trial(root,k)for k in m.g.E.PINS}
    write(dest,report)
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
