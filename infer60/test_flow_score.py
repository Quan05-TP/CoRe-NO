"""Small independent calculations of weighted regrets and deletion impacts."""
import numpy as np
import torch
from . import inference62 as I,reduce62 as R
from .forecast62 import FIELDS
from .ledger62 import units


def check():
    torch.manual_seed(584029)
    rng=np.random.default_rng(115451)
    I.DRAWS=160
    ks=dict(zip(I.PANELS,(3,4,5,6,7)))
    sd,plan=I.weights(ks)
    keep={}
    torch.set_num_threads(1)
    for p in I.PANELS:
        n=ks[p]
        idx=np.arange(n).repeat(np.arange(n)+1)
        rows=len(idx)
        y=torch.randn(rows,16,dtype=torch.double)
        trials=[]
        for slot in range(8):
            x=torch.randn(rows,len(I.MODEL),6,16,dtype=torch.double)
            x[:,I.MODEL.index("Zero")]=0.
            pick=torch.randint(6,(rows,len(I.STRATEGY)))
            pick[:,R.FIX]=torch.arange(6)
            e,decision,paid,data=R.risks(x,y,pick,idx,n)
            trials.append({k:v.numpy()for k,v in data.items()})
            if slot==0:
                t=torch.ones(rows,6,1,dtype=torch.double)
                q=torch.randn(rows,6,len(FIELDS)+33,dtype=torch.double)
                orders=dict(bound=rng.random((2,rows,6)),mean=rng.random((2,rows,6)))
                data,notes,actions=R.diagnostics({},x,q,t,y,pick,orders,0,e,paid)
                assert len(notes)==30 and len(actions)==len(R.CONTROL)
                for j in (0,4,17):
                    for k in (0,13,24,65):
                        a=x[range(rows),j,pick[:,k]]-y
                        v=torch.linalg.vector_norm(a-a.mean(1,True),dim=1)*.25
                        ref=trials[-1]["grid"][:,j,k,0]
                        np.testing.assert_allclose(np.bincount(idx,weights=v.numpy()),ref)
        keep[p]={k:np.stack([u[k]for u in trials])for k in trials[0]}
    for v in ("paid","decision","joint","Back"):
        out=[]
        for p in I.PANELS:
            data=keep[p]
            S=I.compute(data,v,sd,plan[p],"cpu")
            if v=="decision":
                for j in (0,10,16):
                    val=np.zeros(2)
                    q=plan[p][j]
                    for i in range(8):
                        dist=q@data["frequency"][i]
                        bills=np.tensordot(q,data["fixed"][i],axes=1)
                        val+=sd[j,i]*(dist@bills)/dist.sum()
                    np.testing.assert_allclose(val/(q@data["target"][0]),S[j,-2])
            if v!="Back":
                sensitivity=I.influence(data,p,"time",v)
                assert len(sensitivity)==ks[p]
                for row in sensitivity:
                    remove=row["deleted"]
                    subset=np.delete(I.terms(data,v),remove,axis=1)
                    mass=np.delete(data["target"][0],remove,axis=0).sum(0)[0]
                    result=subset.sum(1).mean(0)[:,0]/mass
                    if v=="decision":
                        a=np.delete(data["frequency"],remove,1).sum(1)
                        b=np.delete(data["fixed"],remove,1).sum(1)
                        result[-2]=((a*b[:,:,0]).sum(1)/a.sum(1)).mean()/mass
                        result=result[:-1]
                    np.testing.assert_allclose([row["score"],row["best"]],[result[0],result[1:].min()])
            out.append(S)
        S=np.stack(out)
        ranking,effects,detail=I.evaluate(v,"time",S,("OneSweep",))
        for k,panels in I.MACRO.items():
            arr=np.stack([out[I.PANELS.index(p)]for p in panels])
            if v=="decision":arr=arr[:,:,:-1]
            envelope=arr[:,:,1:,0].min(2).mean(0)
            single=arr[:,:,1:,0].mean(0).min(1)
            for basis,z in (("Envelope",envelope),("Single",single)):
                row,=[r for r in effects if r["reference"]==basis and r["panel"]==k]
                value=100*(1.-arr[:,:,0,0].mean(0)/z)
                np.testing.assert_allclose([row["gain"],row["low"],row["high"]],
                   [value[0],*np.quantile(value[9:],[.025,.975])])
        print("validated",v,len(ranking),len(effects),flush=True)
    for d in (27,75):
        sample=(rng.normal(size=(128,d))*np.exp(rng.uniform(-66.,66.,size=(128,1)))).astype("f")
        sample[:2]=0.
        scaled,factor=units(sample)
        assert np.array_equal(scaled*factor,sample)
    print("end",flush=True)


if __name__=="__main__":check()
