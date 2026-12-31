"""Old studies only. Verify exact baseline preservation and deletion."""
import torch,sys,time
from pathlib import Path
from . import memory80 as m,opened80 as dev,replay69,layout74 as l
from .registry import table,ar


def check(h,q,g,anchor):
    x,y=l.gather(h,g)
    x=x[:,:,0]
    z=m.raw(anchor,g,torch.cat((x,q),1))
    result=m.calibrate(h,q,g,z[:,:20],z[:,20:])
    torch.testing.assert_close(result[:,:,::7],z[:,20:],atol=2.e-14,rtol=1.e-11)
    # Novel data can change held-out targets but cannot influence the
    # smoother applied to those same targets from the other corners.
    _,_,idx=l.past(g)
    alt=h.clone()
    alt[:,idx[:5].flatten()]+=alt.std()*1.7+1.
    u=m.smooth(x,q,g,h)[0]
    v=m.smooth(x,q,g,alt)[0]
    assert (u[:,:,:5,:5]==0.).all()
    torch.testing.assert_close(u[:,:,:5],v[:,:,:5],atol=5.e-10,rtol=1.e-8)
    return result


@torch.no_grad()
def run(job,home):
    torch.set_num_threads(3)
    start=time.time()
    anchor=replay69.old_model(home,0,"SelfScale","fixed","cpu")
    rows=[]
    for p,d,g,h,q,y in dev.studies(home,(14,4),"cpu"):
        z=torch.cat([check(a,b,g,anchor)for a,b in zip(h.split(24),q.split(24))])
        assert z.isfinite().all()
        ratio,allerr=dev.ratios(z,y)
        for k,w,v in zip(m.NAMES,ratio,allerr):
            rows.append(dict(panel=p,gap=g,slot=0,method=k,error=w,full=v))
        print("checked",p,g,len(h),m.NAMES[ratio.index(min(ratio))],round(min(ratio),5),
              round(time.time()-start,2),flush=True)
    table(job/"ds.csv",rows)
    print("end",flush=True)


if __name__=="__main__":
    job,path=sys.argv[1:]
    run(Path(job),Path(path))
