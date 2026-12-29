"""Small independent calculations of weighted regrets and deletion impacts."""
import numpy as np
import torch
from . import inference63 as I,reduce63 as R
from .forecast63 import FIELDS
from .ledger63 import units
from . import report63,verify63,orders63


def check():
    torch.manual_seed(584029)
    rng=np.random.default_rng(115451)
    I.DRAWS=160
    ks=dict(zip(I.PANELS,(3,4,5,6,7,8,9)))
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
                q=torch.rand(rows,6,len(FIELDS),dtype=torch.double)
                orders=dict(criteria=1.-torch.nn.functional.one_hot(pick[:,:len(R.RULES)],6).double().numpy())
                data,notes,actions=R.diagnostics({},x,q,t,y,pick,orders,e,paid)
                assert len(notes)==32 and len(actions)==len(R.CONTROL)
                for j in (0,4,17,76,78):
                    for k in (0,13,24,65,71):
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
        stock=dict(zip(I.PANELS,out))
        stock["Boiling"]=np.stack(out[1:4]).mean(0)
        for k,panels in I.MACRO.items():
            arr=np.stack([stock[p]for p in panels])
            if v=="decision":arr=arr[:,:,:-1]
            base=arr[:,:,1:,0]
            single=base.mean(0).min(1)
            envelope=base.min(2).mean(0) if k!="Boiling" else single
            cohorts=base.min(2).mean(0)
            if "Boiling" in panels:
                cohort=np.stack(out[1:4])[:,:,1:arr.shape[2],0].min(2).mean(0)
                j=panels.index("Boiling")
                cohorts=cohorts+(cohort-base[j].min(1))/len(panels)
            for basis,z in (("Envelope",envelope),("Single",single),("Cohorts",cohorts)):
                row,=[r for r in effects if r["reference"]==basis and r["panel"]==k]
                value=100*(1.-arr[:,:,0,0].mean(0)/z)
                np.testing.assert_allclose([row["gain"],row["low"],row["high"],row["low_sim"]],
                   [value[0],*np.quantile(value[9:],[.025,.975,.00625])])
        print("validated",v,len(ranking),len(effects),flush=True)
    for d in (27,75):
        sample=(rng.normal(size=(128,d))*np.exp(rng.uniform(-66.,66.,size=(128,1)))).astype("f")
        sample[:2]=0.
        scaled,factor=units(sample)
        assert np.array_equal(scaled*factor,sample)
    print("end",flush=True)


if __name__=="__main__":check()
