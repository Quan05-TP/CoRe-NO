"""Check every paired training view against its underlying exterior record.

The original accelerator-generated feature reads are never replaced here.
Run on CPU. Verify raw history/packet origin plus feature/output alignment.
"""
from pathlib import Path
import sys,time,torch
from . import proxy116 as p
from .registry import ar,table


@torch.no_grad()
def run(home,root,i):
    torch.set_num_threads(1)
    started=time.time()
    net=p.anchor(home,i,"cpu")
    rows=[]
    dst=home/p.ROOT/str(i)
    for r in ("choice","field"):
        tape=ar.get(home/p.tr.CACHE/str(i)/f"{r}.json")
        plan=list(p.plan(i,r))
        assert len(tape)==len(plan)==p.tr.SIZE[r]//1024
        for j,(src,k,g) in enumerate(plan):
            saved=dst/f"{r}_{j}.json"
            for trial in range(800):
                if saved.is_file():break
                time.sleep(10)
            rec=ar.get(saved)
            assert rec["stream"]==tape[j]["sha"] and rec["clock"]==p.CLOCK
            assert rec["net"]==p.DIGEST[i] and rec["backend"]=="cpu"
            assert (rec["source"],rec["number"],rec["gap"])==(src,k,g)
            h,q,key=p.original(home,i,r,src,k,g,"cpu")
            assert key==rec["origin"] and h.shape==(2048,4060) and q.shape==(2048,75)
            rel,flat,count,context=p.compare(home,i,r,j,g,h,q,tape[j])
            data=ar.load(saved.with_suffix(".npz"),rec["sha"])
            a=torch.from_numpy(data["proxy"]).flatten(0,1)
            assert a.shape==(2048,21,16) and a.isfinite().all()
            # Replay a full-size block, rotating the offset across files.
            win=slice(128*((7*j+i)%16),128*((7*j+i)%16+1))
            ref=p.proxy(net,h[win],q[win,None],g)
            peak=float((a[win]-ref).abs().max())
            torch.testing.assert_close(a[win],ref,rtol=.0001,atol=.00003)
            rows.append(dict(slot=i,role=r,group=j,kind=src,k=k,gap=g,origin=key,
                      tape=rec["stream"],anchor=rec["sha"],rel=rel,flat=flat,
                      context=count,peak=context,replay=peak))
            if j%16==0:print(i,r,j,round(time.time()-started),flush=True)
        assert len(ar.get(dst/f"{r}.json"))==len(plan)
    table(root/f"check{i}.csv",rows)
    print("end",i,len(rows),max(x["rel"]for x in rows),sum(x["context"]for x in rows),
          max(x["peak"]for x in rows),max(x["replay"]for x in rows),flush=True)


if __name__=="__main__":
    job,path,i,n=sys.argv[1:]
    assert int(n)==8
    run(Path(path),Path(job),int(i))
