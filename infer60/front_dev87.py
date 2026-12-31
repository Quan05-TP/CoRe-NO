"""Reconstruct with a joint front inferred on each exterior square."""
from pathlib import Path
import sys,torch,numpy as np,time
from . import front87 as f, layout74 as l, opened80 as dev, recover80 as probe
from .registry import ar,save,table
from .design80 import rms,ctr

EXTRA=("Mean87","Chosen87","Robust87","Dynamics87","Passive87","ReplayOpposite87","ReplayFree87")


def apply(z,y):
    cost=rms(z[:,:20]-ctr(y)[:,:,None])
    total=rms(ctr(y))
    risk=cost.sum(1)/total.sum(1,True).clamp_min(1.e-30)
    split=cost.unflatten(1,(4,5)).sum(2)/total.unflatten(1,(4,5)).sum(2)[:,:,None].clamp_min(1.e-30)
    score=-28.*(risk+.06).log()
    check=score-3.6*split.std(1).clamp_max(3.)
    cur=z[:,20:]
    def w(x):return torch.einsum("bk,btkd->btd",x.softmax(-1),cur)
    true=check[:,:20:4].softmax(-1)
    def vote(idx):return torch.einsum("bk,btkd->btd",true,cur[:,:,idx:20:4])
    no=check.masked_fill(torch.tensor([j<20 and j%4!=3 or j==23 for j in range(len(f.NAMES))],device=y.device),-torch.inf)
    extra=torch.stack((cur[:,:,:20:4].mean(2),w(score),w(check),vote(0),w(no),vote(1),vote(3)),2)
    return torch.cat((cur,extra),2),risk


def check(h,q,g,z):
    t=q.clone()
    t[:,1:]=2.*t[:,1:]-1.
    b,_=f.bank(g,h.device).packet(h,t)[:2]
    torch.testing.assert_close(z[:,:21],b[:,:21],rtol=5.e-6,atol=1.e-8)
    e=h.clone()
    e[:,l.past(g)[2][:5].ravel()]=55.
    b=f.bank(g,h.device).packet(e,q)[0]
    torch.testing.assert_close(b[:,:5],z[:,:5],rtol=5.e-6,atol=1.e-8)
    return float((b[:,:5]-z[:,:5]).abs().max())


@torch.no_grad()
def run(root,home,i,parts,device):
    start=time.time()
    torch.set_num_threads(3 if device=="cpu"else 1)
    rows=[]
    def iterate():
        for k,g in [(k,g)for k in ("Travel","Bend","Null")for g in (14,4)]:
            h,q,y,v,_=probe.render(3,g,device,k,count=48)
            yield k,g,h,q,y,v
        for n,d,g,h,q,y in dev.studies(home,(14,4),device):
            yield n,g,h,q,y,None
    for j,(n,g,h,q,y,v)in enumerate(iterate()):
        if j%parts!=i:continue
        z,c,s=f.packet(h,q,g)
        leak=check(h[:2],q[:2],g,z[:2])
        p,val=apply(z,l.gather(h,g)[1])
        assert all(t.isfinite().all()for t in (z,c,s,p,val))
        tags=f.NAMES+EXTRA
        file=root/(n+str(g)+".npz")
        sha=save(file,pred=p.cpu().numpy(),all=z.cpu().numpy(),features=c.cpu().numpy(),slope=s.cpu().numpy())
        ar.put(file.with_suffix(".json"),dict(sha=sha,panel=n,g=g,labels=tags,features=f.DETAILS,leak=leak))
        e=dev.ratios(p,y,True)
        cos=float(torch.nn.functional.cosine_similarity(-s[:,20],v,dim=-1).mean())if v is not None else 0.
        print(n,g,*[round(e[j],5)for j in (0,1,2,3,4,20,21,23,-4,-3)],tags[e.index(min(e))],
            round(min(e),5),round(cos,3),round(time.time()-start,2),flush=True)
        for a,arm in enumerate(tags):rows.append(dict(panel=n,gap=g,n=len(h),arm=arm,error=e[a],leak=leak,
                cosine=cos if v is not None else "",proxy=float(val[:,a].mean())if a<len(f.NAMES)else ""))
    table(root/f"summary{i}.csv",rows)
    print("end",i,flush=True)


if __name__=="__main__":
    job,path,slot,num,device=sys.argv[1:]
    run(Path(job),Path(path),int(slot),int(num),device)
