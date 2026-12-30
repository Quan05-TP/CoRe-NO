"""Synthetic-only tests. The score pipeline is exercised without opening an archive."""
import sys
import numpy as np
import torch
from . import reduce67 as r,statistics67 as s,audit67 as a
from .ledger67 import N,NAMES,PRIMARY
from .support67 import EXT_FIELDS
from .select67 import CHANNELS


def verify(device):
    rng=np.random.default_rng(67417)
    speed={"fast":["Gradient"],"end":["Gradient+Back"]}
    def tt(v,dtype=torch.double):return torch.as_tensor(v,device=device,dtype=dtype)
    for track in r.TRACKS:
        m,k=r.books(track)
        assert set(r.COMMON)<=set(m)
        print("panels",track,len(m),len(k),flush=True)
        n=24
        y=rng.normal(size=(n,16))
        y[1]=0.
        x=rng.normal(size=(n,len(m),N,16))
        x[:,m.index("Zero")]=0.
        if track==r.PAST:x[:,m.index("NoHistory")]=x[:,m.index(PRIMARY)]
        acts=rng.integers(N,size=(n,len(k)))
        acts[:,[k.index(q)for q in NAMES]]=np.arange(N)
        z=tt(x)
        u=tt(y)
        p=tt(acts,torch.long)
        e,paid,block=r.risks(z,u,p,3,track)
        raw={k:v.cpu().numpy()for k,v in block.items()}
        cpu=a.direct(lambda j:x[:,:,j],y,acts,np.arange(0,24,8),m,k)
        check=a.compare(raw,cpu)
        assert check["points"]==len(k)*len(m)+len(k)+3
        info=dict(track=track,panel="Sphere",gap=14,slot=0,clock="time")
        q=tt(rng.random((n,N,len(EXT_FIELDS if track==r.PAST else CHANNELS))))
        d=r.diagnose(info,z,u,p,e,paid,q,tt(rng.normal(size=(n,N))))
        assert len(d[1])==40 and len(d[2])==len(k)
        info["panel"]="Channel"
        assert len(list(r.slices(info,u,paid)))>=12
        if track==r.PACK:
            yy=tt(rng.normal(size=(720,16)))
            inputs=tt(rng.normal(size=(720,6,75)))
            inputs[30]=inputs[0]
            ax=p.repeat(30,1)
            ax[30]=ax[0]
            xx=z[:,:1].repeat(30,1,1,1)
            xx[30]=xx[0]
            inst=list(r.ambiguity(dict(info,panel="Source"),yy,ax,inputs,xx))
            assert len(inst)==48 and any(z["exact_floor"]>0. for z in inst)
        data={k:np.stack([v]*8)for k,v in raw.items()}
        seeds=np.vstack([np.ones(8)/8,np.eye(8),rng.multinomial(8,[.125]*8,16)/8])
        units=np.vstack([np.ones((9,3)),rng.multinomial(3,[1/3]*3,16)])
        for view in (*s.VIEWS,*NAMES):
            ns=s.names(view,track)
            scores=s.compute(data,view,track,seeds,units,device)
            acc=np.stack([scores,scores[:,::-1],scores,scores])
            ranks,effects,per=s.evaluate(track,view,"time",14,acc,speed,"Seed")
            assert len(ranks)==len(ns)*6
            _,aa,_=s.evaluate(track,view,"time",14,acc,speed,"Parameter")
            assert len(aa)*2==len(effects)
            assert (not per)or len(per)==8*len(effects)
            sel={t["reference"]:t for t in effects if t["panel"]=="Primary"}
            assert sel["Single"]["other"]>=sel["Envelope"]["other"]-1.e-12
            if track==r.PACK:s.evaluate(track,view,"time",8,acc[:1],speed,"Seed",True)
            if view in s.VIEWS:
                inf=s.deletion(data,track,view,14,"time","Sphere",{"Sphere":[dict(group=i)for i in range(3)]},"Seed")
                assert len(inf)==3
            if view=="decision":
                for j in range(9,25):
                    d=units[j]
                    weight=d@raw["frequency"]
                    v=np.einsum("n,nao,a->o",d,raw["fixed"],weight/weight.sum())/(d@raw["target"])
                    np.testing.assert_allclose(scores[j,-2],v)
    print("independent scoring, paired draws and challenger re-selection passed",flush=True)


if __name__=="__main__":verify(sys.argv[1]if len(sys.argv)>1 else "cpu")
