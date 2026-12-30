"""Qualify the angular quadrature, the held-out block and the policy interface."""
from pathlib import Path
import numpy as np,torch,sys
from scipy.special import j0
from . import compare79 as c,source74 as sim,stats79 as stats
from .registry import ar,table,SLOTS
from .report69 import archive
from reach53.budget import configure


@torch.no_grad()
def run(home,i,dest):
    configure()
    out=[]
    for v in stats.VIEWS:
        assert all(k and len(k)==len(set(k))for k in stats.selection(v).values())
    for g in (14,4):
        z=c.m
        pts=z.offsets(g)[0]
        dx=pts[:,None]-pts[None]
        kernel=z.kernels(g)
        worst=0.
        for idx in range(i,len(kernel),8):
            u,angle=z.AXES[idx%len(z.AXES)]
            r=z.RADII[(idx//len(z.AXES))%len(z.RADII)]
            width=z.WIDTH[idx//(len(z.AXES)*len(z.RADII))]
            # Re-evaluate without splines, with explicit rotated coordinates.
            basis=np.array([[np.cos(angle),-np.sin(angle)/u],[np.sin(angle),np.cos(angle)/u]])
            q=np.linalg.norm(dx@basis,axis=-1)
            d,back=np.unique(q,return_inverse=True)
            s=np.linspace(-4.,4.,65)
            f=np.maximum(0.,1.+width*s)
            a=f*np.exp(-.5*s*s)
            direct=(j0(d[:,None]*r*f)@(a/a.sum()))[back.ravel()].reshape(q.shape)
            worst=max(worst,float(np.max(np.abs(kernel[idx]-direct))))
        assert worst<2.e-10,worst
        b=z.bank(g,torch.device("cuda:0"))
        h,v,y=sim.fetch(home,i,"field",g,i%3)
        h=h[:4]
        v=v[:4,None].clone()
        base=c.build(home,i,"fixed","buy")[0][0][0]
        s=c.history(g,h,base)
        before=c.prices(g,v[:,:,0,:27],s)
        v[...,27:]=v[...,27:]*-12.+1.
        torch.testing.assert_close(before,c.prices(g,v[:,:,1,:27],s),atol=0.,rtol=0.)
        raw=b.support(h)
        hold=((raw.sum(1,True)-raw)/3.)
        blocked=h.clone()
        id0=i%4
        pos=torch.cat((b.x.reshape(4,-1),b.y.reshape(4,-1)),1)
        blocked[:,pos[id0]]*=1.76
        n=b.support(blocked)
        other=((n.sum(1,True)-n)/3.)
        err=float((hold[:,id0]-other[:,id0]).abs().max())
        assert err<1.e-9
        for j in range(3):
            q=v[:,:,j]
            z1=b.predict(j,q,raw.mean(1,True))
            z2=b.predict(j,-q,raw.mean(1,True))
            torch.testing.assert_close(z1,-z2,rtol=1.e-8,atol=1.e-8)
        out.append(dict(slot=i,gap=g,kernels=len(range(i,len(kernel),8)),pairs=97*97,
                max_diff=worst,held_effect=err,unpaid=0.,checked=1))
        print("complete",i,g,worst,err,flush=True)
    ar.put(dest/f"{i}.json",out)
    print("end",i,flush=True)


def collect(home,dest):
    rows=[r for i in SLOTS for r in ar.get(dest/f"{i}.json")]
    assert len(rows)==16
    print("checked",sum(r["kernels"]*r["pairs"]for r in rows),max(r["max_diff"] for r in rows))
    table(dest/"checks.csv",rows)
    archive(home,dest,["checks.csv"],"audit79_")


if __name__=="__main__":
    job,slot,path=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(job))
    else:run(Path(path),int(slot),Path(job))
