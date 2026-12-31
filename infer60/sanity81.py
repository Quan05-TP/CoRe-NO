"""Source-only checks on every chart path before running expensive fits."""
from pathlib import Path
import sys,torch,time
from . import mixture81 as m,chart81 as ch,source74 as src
from .registry import ar,table


def check(t):
    u=t[:,:m.CHANNELS]
    results=[]
    for k in ch.ARMS+ch.OTHERS:
        torch.manual_seed(9)
        net=ch.make(k).to(t.device)
        start=time.time()
        val=m.loss(net,t[:,:m.CHANNELS+m.EXTRA],0.)
        val.backward()
        with torch.no_grad():
            z=net(u)
            diff=(net(u[:1])-z[:1]).abs().max()
            grads=[w.grad for w in net.parameters()if w.grad is not None]
            assert torch.isfinite(val)and all(w.isfinite().all()for w in grads)
            assert float(diff)<.0001
            dec=net(u.flip(0)).flip(0)
            torch.testing.assert_close(z,dec,atol=.00012,rtol=.0001)
            error=float((z+net(t[:,m.CHANNELS+m.EXTRA:])).abs().max())
            if k in ch.ARMS:assert error<=.0002,error
        results.append(dict(name=k,value=float(val),odd=error,drift=float(diff),
                            params=sum(a.numel()for a in net.parameters()),seconds=time.time()-start))
        print("pass",k,round(float(val),5),float(diff),error,flush=True)
    return results


def run(root,home):
    torch.set_num_threads(3)
    rows=[]
    for g in (14,4):
        f=src.file(home,0,"choice",g,0)
        x=ar.load(f,ar.get(f.with_suffix(".json"))["sha"])
        h,q,y=[torch.as_tensor(x[k][:5])for k in ("h","q","y")]
        a=m.rows(h,q[:,0],g,y)
        b=m.prepare(-h,-q[:,0],g)[0]
        assert torch.isfinite(a).all()
        rows.append(torch.cat((a,b),1))
    table(root/"tests.csv",check(torch.cat(rows)))
    print("end",flush=True)


if __name__=="__main__":
    job,home=sys.argv[1:]
    run(Path(job),Path(home))
