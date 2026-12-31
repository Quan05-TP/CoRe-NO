"""Development only. Materialize moving and fixed spectral laws on identical packets."""
from pathlib import Path
import torch,sys,time
from . import transport86 as op, opened80 as dev, layout74 as l
from .registry import ar,table,save
from .design80 import ctr,rms

EXT=("Replay86","Selected86","Stable86","SignedOnly86","Stationary86","Shrink86")


def replay(pred,feat,y):
    cost=rms(pred[:,:20]-ctr(y)[:,:,None])
    amp=rms(ctr(y))
    denom=amp.sum(1,True).clamp_min(1.e-30)
    val=cost.sum(1)/denom
    corner=cost.unflatten(1,(4,5)).sum(2)/amp.unflatten(1,(4,5)).sum(2)[:,:,None].clamp_min(1.e-30)
    spread=corner.std(1).clamp_max(4.)
    score=-36.*(val+.055).log()
    choice=score-3.4*spread
    current=pred[:,20:]
    def avg(v):return torch.einsum("bk,btkd->btd",v.softmax(-1),current)
    def menu(l):
        return avg(choice.masked_fill(torch.tensor([j not in l for j in range(len(op.NAMES))],
                                                device=y.device),-torch.inf))
    whole=avg(score)
    limited=avg(choice)
    gain=(val.amin(-1)-.81).clamp(0.,.20)*4.3
    w=feat[:,20:,3:4]
    stable=w*limited+(1.-w)*current[:,:,7]
    ext=torch.stack((whole,limited,stable,menu([0,6,9,10,11,12,13]),
                         menu([1,4,5,7,8,14]),limited*(1.-gain[:,None,None])),2)
    return torch.cat((current,ext),2),val


def check(h,q,g,a):
    q2=q.clone()
    q2[:,1:]=.01-1.5*q2[:,1:]
    b,_=op.packet(h,q2,g)
    torch.testing.assert_close(a[:,:21],b[:,:21],rtol=1.e-6,atol=1.e-8)
    e=h.clone()
    ii=torch.as_tensor(l.past(g)[2][:5].ravel(),device=h.device)
    e[:,ii]=3.e2*e[:,ii]-.1
    b,_=op.packet(e,q,g)
    torch.testing.assert_close(a[:,:5],b[:,:5],rtol=1.e-6,atol=1.e-8)
    return float((a[:,:5]-b[:,:5]).abs().max())


@torch.no_grad()
def run(root,home,i,parts,device):
    start=time.time()
    torch.set_num_threads(3 if device=="cpu"else 1)
    rows=[]
    for j,(panel,d,g,h,q,y)in enumerate(dev.studies(home,(14,4),device)):
        if j%parts!=i:continue
        batches=6 if device=="cpu"else 16
        out=[op.packet(a,b,g)for a,b in zip(h.split(batches),q.split(batches))]
        z,features=map(torch.cat,zip(*out))
        leak=check(h[:2],q[:2],g,z[:2])
        p,cost=replay(z,features,l.gather(h,g)[1])
        f=root/(panel+str(g)+".npz")
        sha=save(f,all=z.cpu().numpy(),feat=features.cpu().numpy(),pred=p.cpu().numpy())
        ar.put(f.with_suffix(".json"),dict(sha=sha,labels=op.NAMES+EXT,leak=leak,panel=panel,g=g))
        e=dev.ratios(p,y,True)
        ix=e.index(min(e))
        print(panel,g,len(h),*(round(e[k],5)for k in (0,1,2,4,5,7,12,-4)),(op.NAMES+EXT)[ix],round(e[ix],5),round(time.time()-start,1),flush=True)
        for a,k in enumerate(op.NAMES+EXT):
            rows.append(dict(panel=panel,gap=g,n=len(h),arm=k,error=e[a],
                 proxy=float(cost[:,a].mean())if a<len(op.NAMES)else "",leak=leak))
    table(root/f"summary{i}.csv",rows)
    print("end",i,flush=True)


if __name__=="__main__":
    job,path,slot,num,device=sys.argv[1:]
    run(Path(job),Path(path),int(slot),int(num),device)
