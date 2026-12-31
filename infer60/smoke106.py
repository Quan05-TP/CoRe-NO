"""Source-only test for exact corner deletion, and the final composite on both gaps."""
from pathlib import Path
import sys,time,torch
from . import final106 as f,donor106 as a,state105 as s,common96 as c,pre105 as demo
from . import speed98 as k,source74 as src
from .registry import table
from reach53.budget import configure


@torch.no_grad()
def run(home,root,i):
    configure()
    g=(14,4)[i]
    models=c.n1.tune.models(home,i,"time",k.KEYS[81],"cuda")
    h,q,y=src.fetch(home,i,"field",g,0)
    h,q=h[:4],q[:4,:1].repeat(1,2,1)
    check=a.check(models,h,q,g)
    print("deleted",g,check,flush=True)
    # Duplicate h and the first query, then intervene only on second.
    h[1]=h[0]
    q[1,0]=q[0,0]
    q[1,1]*=-3.
    h[2:]=0.
    q[2:]=0.
    h[3]=.375
    q[3]=.375
    lin=c.linear(h,q,g)
    aux=c.common(h,q,g)
    values=a.predict(models,h,q,g)
    x={k:s.fit(h,q,g,k)for k in ("free","exterior")}
    u=aux["unit"][:,20:].cpu()
    views=f.cache(dict(base=x["free"],free=x["free"],frozen=x["free"]),u,g)
    cpu=lambda v:{k:w.cpu()for k,w in v.items()}
    out=f.combine(g,cpu(lin),cpu(aux),x["exterior"],views,values.cpu())
    z=out["pred"]
    peak=z[0,0].abs().amax().clamp_min(1.e-30)
    err=float((z[0,0]-z[1,0]).abs().amax()/peak)
    assert err<.00015 and z.isfinite().all() and z[2:].abs().amax()<1.e-13,err
    table(root/f"tests{i}.csv",[dict(gap=g,slots=z.size(2),replicate=check,change=err,
            quiet=float(z[2:].abs().amax()),block=1)])
    print("end",i,g,z.size(2),err,flush=True)


if __name__=="__main__":
    root,i,path=sys.argv[1:]
    run(Path(path),Path(root),int(i))
