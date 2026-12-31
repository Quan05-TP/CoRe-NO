"""Measure synchronized cost on separate source episodes. No test data."""
from pathlib import Path
import sys,torch,numpy as np,time
from . import common96 as c,packet96 as d,state94 as s,double97 as v,reconcile98 as r
from . import source74 as src,adapt74 as old, history88 as h8,mixture81 as x8,network80 as n8
from .registry import table,ar
from reach53.budget import clock,configure


KEY91="67e0b44d68e5d688aa0aa10d424a36d5a0c343c408d555e10163a3de50c559c3"
KEYS={**d.MODELS,91:KEY91}


def measure(out,slot,g,n,method,fn,trials=7):
    prev=None
    traces=[]
    for i in range(trials+1):
        torch.cuda.reset_peak_memory_stats()
        start=clock("cuda")
        y=fn()
        elapsed=clock("cuda")-start
        peak=torch.cuda.max_memory_allocated()
        assert y.isfinite().all()
        if prev is not None:
            torch.testing.assert_close(prev,y,atol=1.e-9,rtol=1.e-5)
            traces.append((elapsed,peak))
        prev=y.detach().clone()
        del y
    out.append(dict(slot=slot,gap=g,batch=n,method=method,trials=trials,median_ms=1000.*np.median(
        [t[0]for t in traces]),min_ms=1000.*min(t[0]for t in traces),peak=max(t[1]for t in traces)))
    print("timed",method,g,n,round(out[-1]["median_ms"],3),flush=True)


@torch.no_grad()
def profile(home,root,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    models=c.base_model(home,i,"fixed",KEYS,"cuda",True)
    anchor=models[0][0][0][0]
    out=[]
    for g in (14,4):
        h0,q0,_=src.fetch(home,i,"field",g,0)
        for n in (1,4):
            h=h0[:n].contiguous()
            q=q0[:n,:1].contiguous()
            def run(name,fn,trials=7):measure(out,i,g,n,name,fn,trials)
            run("AKR",lambda:old.akr(q,g,0))
            run("H53",lambda:old.h53(anchor,q,g,0))
            run("FullHistoryClassicBatch",lambda:c.c.m.predict(h,q,g,anchor))
            run("TraceLibraryBatch",lambda:c.c.linear(h,q,g))
            for name,net in models[81].items():
                def single():
                    x,z=x8.prepare(h,q[:,0],g)
                    return net(x).double()*z
                run(name,single)
            for name,net in models[91].items():
                def one():
                    x,z=c.n9.prepare(h,q,g)
                    return net(x[:,0]).double()*z
                run(name,one)
            def first():return s.read(h,q,g,batch=2)
            def second():return v.read(h,q,g,batch=2)
            run("HistoryStateFirst",lambda:first()[0],3)
            run("HistoryStateSecond",lambda:second()[0],3)
            def joint():
                a,b=first()
                e,f=second()
                unit=c.tr.du.signature(q,g)[1]
                return r.profiler(torch.cat((a,e),2),torch.cat((b,f),2),unit)
            run("StateAndEvidence",lambda:joint()[0],3)
            def primary():
                x=c.tr.packet(h,q,g)
                f,fd,axis=c.fr.packet(h,q,g,batch=4)
                t,stats=c.trans.packet(h,q,g)
                linear=c.c.linear(h,q,g)
                chart=h8.chart(models[81]["Chart81"],c.c.history(h,q,g),g)
                z,info=c.b.evaluate(x,g,linear,f,fd,t,chart)
                return z
            run("Bridge",primary,5)
            # Same predictions, clock and diagnostic banks acquired for
            # the direct comparison of the state readouts.
            def linked():
                z=primary()
                b=joint()
                return r.apply(b,z[:,:,0],z[:,:,1])[0]
            run("MatchedStateBank",linked,3)
    table(root/f"elapsed{i}.csv",out)
    print("end",i,flush=True)


if __name__=="__main__":
    root,i,path=sys.argv[1:]
    profile(Path(path),Path(root),int(i))
