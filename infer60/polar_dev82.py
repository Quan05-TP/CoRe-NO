"""Check phase alignment at fixed spatial marginals without target input to inference."""
import torch,numpy as np,sys,time
from pathlib import Path
from . import polar82 as a,layout74 as l,opened80 as o,recover80 as probe,adapt74 as base
from .registry import ar,table,save


def trial(h,q,g,steps):
    past,now,fit=a.apply(h,q,g,steps)
    hist,prev=past[:2]
    cur,e,body,signal=now
    x,y=l.gather(h,g)
    target=a.ctr(y)
    loss=a.rms(hist-target[:,:,None,None,None,:]).sum(1)
    ref=a.rms(target).sum(1)
    cost=loss/ref.clamp_min(1.e-30)[:,None,None,None]
    # Select exposure and noise floor separately within each intervention.
    # Do not use the test error or the hidden response in this choice.
    def join(t):return t.transpose(1,2).flatten(2)
    w=join(-18.*(cost+.04).log()).softmax(-1)
    mix=(cur.transpose(2,3).flatten(3,4)*w[:,None,:,:,None]).sum(3)
    energy=(-e.clamp(-40.,40.)).mean(-1)
    out=torch.cat((mix,*cur.unbind(2)[0].unbind(3),cur[:,:,1,:,0],cur[:,:,2,:,0]),-2)
    p,nug,size=fit
    a0,b,u,v=p.unbind(-2)
    coh=(u.square()+v.square())/(a0*b).clamp_min(1.e-90)
    assert coh.max()<=.985**2+1.e-8
    assert body[...,1].min()>-1.e-7 and (body[...,0]-body[...,1]).min()>-1.e-6
    K=a.library(g,h.device).k
    direction=v@K
    return out,cur,cost,signal,direction,body,energy


@torch.no_grad()
def run(dest,home,limit,device,slot=0,parts=1,steps=12):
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
        raw=[trial(u,z,g,steps)for u,z in zip(h.split(batch),q.split(batch))]
        out,cur,cost,score,w,r,e=map(torch.cat,zip(*raw))
        assert all(torch.isfinite(x).all()for x in (out,cur,cost,score,w,r,e))
        ref=a.rms(a.ctr(y)).sum()
        val=a.rms(a.ctr(y)[:,:,None]-out).sum((0,1))/ref
        angular=float(torch.nn.functional.cosine_similarity(w,v,dim=-1).mean())if v is not None else 0.
        print(p,g,len(h)," ".join(f"{t:.4f}"for t in val[:4]),
            " ".join(f"{t:.3f}"for t in score.mean(0)),round(angular,4),round(time.time()-start,2),flush=True)
        for i,z in enumerate(val):
            rows.append(dict(panel=p,gap=g,n=len(h),scale=("Replay","Prior","PriorSoft","PriorDamped","Local","Joint")[i//4],
                      method=a.MODES[i%4],error=float(z),angle=angular,
                      **{k:float(t)for k,t in zip(("odd","even"),score.mean(0))}))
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
