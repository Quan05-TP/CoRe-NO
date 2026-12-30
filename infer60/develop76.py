"""Development on the four previously published numerical systems only."""
from pathlib import Path
import sys,torch,numpy as np
from reach53.budget import configure
from . import pilot76 as dev,compare76 as c,transfer76 as tr
from .registry import ar,TICKS,SLOTS,table


@torch.no_grad()
def run(home,i,root):
    configure()
    rows=[]
    codes,records=c.weights(home,i)
    assert len(records)==44
    for t in TICKS:
        choose=c.build(home,i,t,"buy")
        read=c.build(home,i,t,"read")
        for g in (14,4):
            for k in range(4):
                source=(dev.score74,dev.score75)[k//2]
                name=source.db.NAMES["field"][k%2]
                book=source.card(home,"field",dev.KEYS[k//2])[0]
                def load(r):return torch.as_tensor(source.db.data(home,"field",book,name,1,g,r),device="cuda")
                h,x,v,y=map(load,("history","pilot","extra","answer"))
                hist=c.a.summarize(g,h)
                costs=c.order(g,hist,x,choose[1])
                a=costs.argmin(-2)
                n,m=x.shape[:2]
                z=[]
                for j in range(3):
                    q=torch.cat((x,v[:,:,j]),-1)
                    base=c.fe.anchor.h53(read[0][0],q,g,j)
                    out=c.recover(g,j,h,hist,q,base,read[1],read[0][0])
                    z.append(out)
                    assert out.isfinite().all()
                    if g==14 and t=="fixed"and i==k:
                        # End-to-end check with a real reading and no access
                        # to H76 books or reserved answers.
                        b=tr.acquire(g,h[:3].cpu().numpy(),x[:3].cpu().numpy(),choose)
                        c.validate(b,"buy")
                        np.testing.assert_array_equal(b["action"][...,:a.size(-1)],a[:3].cpu().numpy())
                        if j==0:
                            f0=[]
                            u0=[]
                            for j0 in range(3):
                                q0=torch.cat((x[:3],v[:3,:,j0]),-1)
                                legacy=c.baseline(q0.cpu().numpy(),g,j0)
                                f,s=c.read(g,j0,h[:3],q0,read,torch.as_tensor(legacy,device="cuda"))
                                f0.append(f.cpu().numpy())
                                u0.append(s.cpu().numpy())
                            c.validate(dict(field=np.stack(f0,2),signal=np.stack(u0,2)),"read")
                            torch.testing.assert_close(f0[0][:,:,:len(c.NEW)],out[:3].cpu().numpy(),rtol=5.e-4,atol=2.e-5)
                fields=torch.stack(z,2)
                err=fields-y[:,:,None,None]
                fixed=torch.arange(3,device=x.device).expand(n,m,3)
                ids=torch.cat((a,fixed),-1)
                for component,fn in (("center",c.a.ctr),("full",lambda u:u)):
                    w=c.a.rms(fn(err))
                    v0=torch.arange(n,device=x.device)[:,None,None]
                    u0=torch.arange(m,device=x.device)[None,:,None]
                    val=(w[v0,u0,ids].sum((0,1))/c.a.rms(fn(y)).sum()).cpu().numpy()
                    for j,policy in enumerate(c.ORDERS+c.l.LAYOUTS):
                        rows.append(dict(slot=i,clock=t,gap=g,record=name,metric=component,policy=policy,
                            **{z:float(v0)for z,v0 in zip(c.NEW,val[j])}))
                print("complete",i,t,g,name,flush=True)
    table(root/f"dev{i}.csv",rows)
    print("end",i,flush=True)


def collect(root):
    import csv
    data=[list(csv.DictReader(open(root/f"dev{i}.csv")))for i in SLOTS]
    rows=[]
    for group in zip(*data,strict=True):
        info={k:group[0][k]for k in ("clock","gap","record","metric","policy")}
        assert all(all(r[k]==v for k,v in info.items())for r in group)
        avg={k:float(np.mean([float(x[k])for x in group]))for k in c.NEW}
        rows.append(dict(**info,**avg))
        if info["gap"]=="14"and info["clock"]=="fixed"and info["policy"]in ("Resolve","GlobalLaw","Design"):
            print(*list(info.values())[2:],*[round(avg[k],6)for k in (*c.NEW[:6],"Measured","Blend")],flush=True)
    table(root/"dev.csv",rows)
    print("verified",len(rows))


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    if i=="collect":collect(Path(job))
    else:run(Path(path),int(i),Path(job))
