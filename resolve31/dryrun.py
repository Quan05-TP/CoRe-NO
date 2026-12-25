"""Exercise each H31 model, the common reader and independent witness."""
import numpy as np
import torch
from . import learn,plan as A,extended as E,transfer as U,staging as S,deploy,audit,pilot
from escape30 import stage,curriculum,laws
from continuum25 import trial as T,calibrate as C
from inverse29.stage import subset,joined


def models(archive,device="cpu",steps=0,subset=None):
    A.check()
    torch.set_num_threads(1)
    with np.load(archive)as f:
        data=[torch.as_tensor(f["study_"+k+"_"+A.MODE][:1024],device=device)for k in A.I.FAMILIES]
    x=torch.cat([d[:3]for d in data],0).flatten(0,1)
    for tag in (A.ADDED if subset is None else subset):
        k=tag.split(".")[-1]
        if not steps:
            net,fn=learn.model(k,data)
            net.to(device).train()
            p,q=net(x[:,:75])
            val=fn(p,x[:,75:]*40.,q,net)
            val.backward()
            assert torch.isfinite(val)
            assert all(torch.isfinite(t.grad).all() for t in net.parameters()if t.grad is not None)
        else:
            net,m,states=learn.fit(k,397013,data,device=device,batch=8,
                    fixed=steps,quantum=16,maximum=16384,limit=6.)
            net.load_state_dict(states["fixed"])
        net.eval()
        with torch.no_grad():
            a,b=net(x[:,:75])
            p,q,particles,views=net.forecast(x[:,:75])
            assert torch.allclose(a/40.,p) and torch.allclose(b,q)
            assert p.shape==(len(x),160) and q.shape==(len(x),6)
            assert torch.isfinite(particles).all() and torch.isfinite(views).all()
            replica=learn.model(k)[0]
            replica.load_state_dict(net.state_dict(),strict=True)
            T.sanity(net,data)
            print("passed",k,sum(t.numel()for t in net.parameters()),flush=True)
        del net,replica


@torch.no_grad()
def pipeline(folder,styles=("",),test_size=96):
    torch.set_num_threads(1)
    with curriculum.exact():
        (x,y,h),(a,b,r),(v,t,block),labels=E.data(folder)
        top=torch.where(labels==0)[0][:test_size//2]
        mid=torch.where(labels==4)[0][:test_size-len(top)]
        j=torch.stack((top,mid),1).flatten()
        query=v[j]
        src=torch.cat((x,a))
        n=len(x)
        aux=dict(source=(src,C.diagnose(a,A.MODE),torch.cat((y,b)),n),
                 context=joined([h,r]),times={},probes=subset(block,j))
        test=(query,C.diagnose(query,A.MODE),None)
        net=pilot.restore(folder/"plates",pilot.SEEDS[0],A.PRIMARY.split(".")[-1])
        sig=S.atlas.prepare(*E.X.read(folder,"memory"))
        bank=laws.make(A.MODE,"cuda",samples=(65536,32768),cheap=True)
        from . import explore
        spectral=explore.dictionary(folder)
        aux["context"]=tuple(aux["context"][:-1])+(torch.cat(
                  [aux["context"][-1],S.coupling.read(src,spectral)],1),)
        aux["bank"]=(bank,sig,S.carrier.init(A.MODE,"cuda"),spectral)
        aux["probes"]=S.context(query,aux["bank"])
        for opt in styles:
            tag=A.PRIMARY if not opt else "Resolve."+opt
            fields,d=deploy.predict(net,tag,test,None,"cuda",aux)
            assert all(np.isfinite(w).all() for w in fields.values())
            if tag==A.PRIMARY:
                err=audit.check_projection(fields)
                assert err<3.e-4
                print("check",err,flush=True)
            print("pipeline",tag,max(map(max,d["isolation"])),d["raw_rate"][0],flush=True)
