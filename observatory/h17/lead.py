"""Post-H15 equal-length lag check. H17 outcomes are not inputs."""
import json
from pathlib import Path
import sys
import numpy as np
from ..h15 import panels_score, formal, protocol as P
from ..h15.ranges import read

def lag(p,y,inverse):
    """Five common times. Positive means later output compared with earlier truth."""
    if p.shape!=(8,len(y),7,16) or y.shape[1:]!=(7,16): raise ValueError("shape")
    # The two adjacent pairs are (forecast same, target shifted) and the reverse.
    a=p[:,:,1:6,:]
    b=y[None,:,1:6,:]
    def stat(u,v):
        d=np.broadcast_arrays((u*v).sum((-1,-2)),(u*u).sum((-1,-2)),(v*v).sum((-1,-2)))
        return np.stack(d,-1)
    m=np.stack((stat(a,b),stat(a,y[None,:,:5]),stat(p[:,:,2:],b),
                stat(a,y[None,:,2:]),stat(p[:,:,:5],b)),axis=2)
    def cos(t):
        return (t[...,0]/np.sqrt(np.maximum(t[...,1]*t[...,2],1.e-26))).mean(-2)
    aligned,early,late,opposite1,opposite2=cos(m.sum(1))
    # Cluster bootstrap over independent initial conditions. Seed average inside replicate.
    count=inverse.max()+1
    grouped=np.zeros((count,len(p),3,3))
    np.add.at(grouped,inverse,m[:,:,:3,:].transpose(1,0,2,3))
    rng=np.random.default_rng(15172023)
    weights=rng.multinomial(count,np.full(count,1/count),size=10000)
    boot=cos((weights@grouped.reshape(count,-1)).reshape(-1,8,3,3))
    intervals=np.quantile(boot[:,1:]-boot[:,0:1],[.025,.975],axis=0)
    return dict(aligned=aligned,fixed_p=early,fixed_y=late,reverse_fixed_p=opposite1,
                reverse_fixed_y=opposite2,delta95=intervals.T.tolist(),clusters=int(count))

def main(root,replay,pin,out):
    join=panels_score.load(root,replay,pin)
    d=replay/"pred"/"temporal"
    order=(join["inv"][:673,None]*7+np.arange(7)).ravel()
    choice=np.stack([read(d/f"actions_{s}.npz")["action"][order] for s in range(8)])
    results={}
    for arm in (*P.REPLAY,"Trace","TraceJ0"):
        pred=[]
        for name in P.PLANS:
            if arm in P.REPLAY:
                mat=np.stack([read(d/(formal.key("both",name,seed,arm)+".npz"))["raw"] for seed in P.SEEDS])
            else: mat=np.broadcast_to(read(d/f"trace_{name}.npz")[arm],(8,4711,16))
            pred.append(mat[:,order].astype(float))
        act=np.where(choice[:,:,None]==0,*pred).reshape(8,673,7,16)
        for name,ids in join["subsets"].items():
            if name=="Maze":continue
            inv=np.unique(join["initial"][ids],return_inverse=True)[1]
            results[arm+"/"+name]=lag(act[:,ids],join["windows"][ids],inv)
    out.write_text(json.dumps(dict(pin=pin,results=results),indent=2,sort_keys=True,allow_nan=False)+"\n")
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
