"""Check spatial derivative continuation without target input to inference."""
import torch,numpy as np,sys,time
from pathlib import Path
from . import generator81 as a,layout74 as l,opened80 as o,recover80 as probe,adapt74 as base
from .registry import ar,table,save


def trial(h,q,g):
    (hist,r1,e1),(now,r2,e2),(w,score,scales)=a.review(h,q,g)
    x,y=l.gather(h,g)
    def limited(v,z):
        scale=a.rms(a.ctr(base.increments(z,g,0)))
        return v*(1.6*scale[(...,)+(None,)*(v.ndim-3)]/a.rms(v)).clamp_max(1.)[...,None]
    past=limited(hist,x[:,:,0])
    cur=limited(now,q)
    target=a.ctr(y)
    loss=a.rms(past-target[:,:,None,None,None,None,:]).sum(1)
    ref=a.rms(target).sum(1)
    cost=loss/ref.clamp_min(1.e-30)[:,None,None,None,None]
    # Average over generator types, scale exposure and temperature separately
    # for every intervention when determining the transfer error.
    logits=(-14.*(cost+.05).log()).transpose(-2,-1).flatten(1,3)
    wt=logits.softmax(-2)
    mix=(cur.transpose(-3,-2).flatten(2,4)*wt[:,None,:,:,None]).sum(2)
    dynamic=cur[:,:,:,1,:,0]
    out=torch.cat((mix,*dynamic.unbind(2)),-2)
    return out,cur,cost,score,w,r2,e2


@torch.no_grad()
def run(dest,home,limit,device,slot=0,parts=1):
    torch.set_num_threads(3 if device=="cpu"else 1)
    start=time.time()
    rows=[]
    def studies():
        for g in (14,4):
            for k in ("Travel","Bend","Null"):
                h,q,y,v,_=probe.render(0,g,device,k,count=limit or 16)
                yield k,0,g,h,q,y,v
        for tup in o.studies(home,(14,4),device,limit or None):
            yield (*tup,None)
    for j,(p,d,g,h,q,y,v)in enumerate(studies()):
        if j%parts!=slot:continue
        batch=2 if device=="cpu"else 8
        raw=[trial(u,z,g)for u,z in zip(h.split(batch),q.split(batch))]
        out,cur,cost,score,w,r,e=map(torch.cat,zip(*raw))
        assert all(torch.isfinite(x).all()for x in (out,cur,cost,score,w,r,e))
        ref=a.rms(a.ctr(y)).sum()
        val=a.rms(a.ctr(y)[:,:,None]-out).sum((0,1))/ref
        angular=float(torch.nn.functional.cosine_similarity(-w[:,0,:2],v,dim=-1).mean())if v is not None else 0.
        print(p,g,len(h)," ".join(f"{t:.4f}"for t in val[:4]),
            " ".join(f"{t:.3f}"for t in score.mean(0)),round(angular,4),round(time.time()-start,2),flush=True)
        for i,z in enumerate(val):
            rows.append(dict(panel=p,gap=g,n=len(h),scale=("Replay","Historical","Local")[i//4],
                      method=a.HYP[i%4],error=float(z),angle=angular,
                      **{k:float(t)for k,t in zip(a.ALT,score.mean(0))}))
        if limit==0:
            f=dest/(p+str(g)+".npz")
            vals=dict(out=out,cur=cur,cost=cost,score=score,w=w,r=r,e=e,y=y)
            h0=save(f,**{k:t.cpu().numpy()for k,t in vals.items()})
            ar.put(f.with_suffix(".json"),dict(sha=h0,count=len(h)))
    table(dest/f"summary{slot}.csv",rows)
    print("end",slot,flush=True)


if __name__=="__main__":
    dest,home,n,device,*opt=sys.argv[1:]
    run(Path(dest),Path(home),int(n),device,*map(int,opt))
