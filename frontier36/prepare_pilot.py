"""Recreate the shared historical estimate bank for scale_test on development data."""
import torch
import numpy as np
from relay35 import replay,source
from threadpoolctl import threadpool_limits
from . import audit as K,exchange,risk_pilot,risk,stream,forward as F


def run(args,earlier,d36,device="cuda"):
    d35=args[0]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tiny=True
    extra=True
    size=192
    with torch.no_grad(),threadpool_limits(1):

        data=list(replay.released(args,earlier))
        names,ix,x,y,_=risk_pilot.settings(args,"Check",36)
        data+=list(("S"+k,x[ix==i],y[ix==i])for i,k in enumerate(names))
        for key,(a,b),g in exchange.tests(d35,"Check"):
            data.append(("S"+key,a[:36],b[:36]))
        inputs=np.concatenate([a for k,a,b in data])
        outputs=np.concatenate([b for k,a,b in data])[:,source.D.I.CORE].astype(float)
        ptr=np.cumsum([0]+[len(a)for k,a,b in data])
        law,cal,val,labels,names=stream.calibration(args,device,size,extra)
        n=len(cal[0])
        if tiny:
            # Populate the prior from a different split from Cal.
            pool=[]
            for k in ("Layer","path","eddy"):
                with np.load(args[1]/(k+"Study.npz"))as z:
                    v=z["values"]
                    pool.append(torch.as_tensor(v[::max(len(v)//520,1)].copy(),device=device))
                del v
        else:pool=stream.train(args,device)
        print("bank",n,len(inputs),[len(x)for x in pool],flush=True)
        g=risk.geometry(device)
        full,norm,scale,past=F.data(inputs,cal,val,device)
        assert np.array_equal(g[3].cpu().numpy(),source.D.I.CORE)
        cc,xx,cost=F.common(pool,law,cal,full[n:],labels,device,tiny)
        print("common",cost,flush=True)

        def convert(v):return tuple(tuple(b.cpu()for b in piece)for piece in v)
        test=d36/"prepared"
        test.mkdir(exist_ok=True)
        torch.save(dict(cc=convert(cc),xx=convert(xx),cal=cal[1].cpu(),val=val[1].cpu(),
                   names=[k for k,_,_ in data],ptr=ptr,outputs=outputs,groups=names,labels=labels.cpu()),
                   test/"action56.pt")
        for k in ("Chart","March","TravelTrim","Branch","ChartDirect","Flight","FlightReverse","FlightLoose","Transport","SymWide","Aperture"):
            net=next(net for b,net in replay.load(d35/K.model_folder(k),k,3509681)if b=="fixed").to(device)
            q=F.network(net,full,g[3])
            torch.save(q.cpu(),test/(k+".pt"))
            print("prepared",k,tuple(q.size()),flush=True)
