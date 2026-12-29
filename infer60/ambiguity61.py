"""Challenge: recoverability of indistinguishable signed response pairs."""
import sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from .diagnostic import read_control,TAGS,WORLDS,pack
from .passage import states,GAP,BATCH,norm,centered
from .geometry import correct,FIELDS
from .prospect import optimize
from .registry import table,CTRL,TICKS
from .fit import load


@torch.no_grad()
def run(dest,home,slot):
    configure()
    assert torch.cuda.device_count()==1
    banks=[states(GAP,j,"cuda")for j in range(6)]
    rows=[]
    def tt(x):return torch.as_tensor(x,device="cuda")
    for family in TAGS:
        data=read_control(home,family,GAP)
        h=tt(data["y"].astype("d"))
        x=tt(pack(data["x"].reshape(-1,6,75),GAP)[1])
        y=h.reshape(-1,16)
        rule,u,flat=optimize(x[:,0,:27],banks)
        a=rule[:,0]
        g=u[:,1].clone()
        g.scatter_(1,a[:,None],torch.inf)
        cert=(u[:,0].min(1).values<g.amin(1))&~flat
        assert a.view(-1,4,2)[:,1:].diff(1,2).eq(0).all()
        for clock in TICKS:
            net,_=load(home/CTRL,slot,"Gradient",clock)
            out=[]
            for i in range(6):
                result=[]
                for b in x[:,i].contiguous().split(BATCH):
                    ref=net(b)
                    new,tag=correct(b[:,:75],ref,*banks[i])
                    result.append(torch.cat([new[:,0],ref,tag],1))
                out.append(torch.cat(result))
            arr=torch.stack(out,1)
            selected=arr[torch.arange(len(arr),device="cuda"),a]
            pred,ref,aux=selected.split((16,16,len(FIELDS)),1)
            signal=norm(centered(y)).view(-1,4,2)
            risk=norm(centered(pred-y)).view(-1,4,2)
            old=norm(centered(ref-y)).view(-1,4,2)
            sigma=aux[:,FIELDS.index("predicted_rms")].view(-1,4,2)
            # Paired risk at least one if the packet is identical.
            f=centered(pred).view(-1,4,2,16)
            assert torch.allclose(f[:,1,0],f[:,1,1],rtol=1.e-5,atol=1.e-7)
            assert (risk[:,1].mean(1)+1.e-7>=signal[:,1].mean(1)).all()
            for j,w in enumerate(WORLDS):
                den=signal[:,j].sum()
                def relative(z):return (z/den).item()
                rows.append(dict(law=family,kind=w,slot=slot,clock=clock,
                    ratio=relative(risk[:,j].sum()),base=relative(old[:,j].sum()),
                    uncertainty=relative(sigma[:,j].sum()),
                    response=relative(norm(f[:,j,0]-f[:,j,1]).sum()),
                    certified=cert.view(-1,4,2)[:,j].double().mean().item(),
                    changed=(aux[:,9]>1.e-12).view(-1,4,2)[:,j].double().mean().item(),
                    accepted=aux[:,0].view(-1,4,2)[:,j].mean().item()))
            print("complete",slot,family,clock,flush=True)
    table(dest/f"cases{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[3]),int(sys.argv[2]))
