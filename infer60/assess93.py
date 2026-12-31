"""Cross-validate the identified law on old systems and simulation pairs."""
from pathlib import Path
import sys,time,numpy as np,torch
from . import propagation93 as dyn,opened80 as old,paired90 as src,probe90 as twin
from . import layout74 as l
from .registry import save,table,ar
from .design80 import ctr,rms

ROOT="propagate93a"


def path(root,n,g):return root/f"{n}{g}.npz"


def bank(h,q,g,batch):
    return tuple(map(torch.cat,zip(*(dyn.read(a,b,g)for a,b in zip(h.split(batch),q.split(batch))))))


def cost(z,y):
    return rms(z-ctr(y)[:,:,None]).sum((0,1))/rms(ctr(y)).sum()


def detail(home,root,i,t,device,batch):
    start=time.time()
    rows=[]
    for j,(n,d,g,h,q,y)in enumerate(old.studies(home,(14,4),device)):
        if j%t!=i:continue
        z,m=bank(h,q,g,batch)
        f=path(root,n,g)
        sha=save(f,pred=z.cpu().numpy(),meta=m.cpu().numpy())
        ar.put(f.with_suffix(".json"),dict(panel=n,gap=g,sha=sha,arms=dyn.NAMES,stats=dyn.FEATURES))
        proxy=cost(z[:,:20],l.gather(h,g)[1])
        target=cost(z[:,20:],y)
        for k,label in enumerate(dyn.NAMES):
            rows.append(dict(panel=n,gap=g,arm=label,proxy=float(proxy[k]),error=float(target[k]),
                       **{s:float(m[:,u].mean())for u,s in enumerate(dyn.FEATURES)}))
        print(n,g,dyn.NAMES[proxy.argmin()],dyn.NAMES[target.argmin()],float(target.min()),
              round(time.time()-start,1),flush=True)
    table(root/f"summary{i}.csv",rows)

def pairs(home,root,i,t,device,batch):
    start=time.time()
    rows=[]
    perf=[]
    for j,(g,m)in enumerate((g,m)for g in src.GAPS for m in src.MODES):
        if j%t!=i:continue
        for sc in src.FAMILIES:
            h,q,y=twin.read(home/"verify90a",m,g,sc,device,"verify")
            z,v=bank(h,q,g,batch)
            f=path(root,m+"_"+sc+"_",g)
            sha=save(f,pred=z.cpu().numpy(),meta=v.cpu().numpy())
            ar.put(f.with_suffix(".json"),dict(mode=m,gap=g,scenario=sc,sha=sha,arms=dyn.NAMES))
            score=twin.score(z[:,20:],y,dyn.NAMES,g,m,sc,i)
            rows+=score
            if sc!="Unseen":
                for b in range(len(y)):
                    width=(4.8,8.,12.,16.)[b%4]
                    seed=src.units("verify",g,m,b)
                    xx=src.draw(seed,g,m,width,sc)
                    vec=xx[4]
                    speed=xx[5]
                    for direction in (0,1):
                        for k,col in (("first",0),("third",3)):
                            val=v[2*b+direction,col:col+2].cpu().numpy()
                            pred=(1.-2*direction)*val
                            true=vec*speed/(.28 if m=="Disperse"else 1.)
                            perf.append(dict(scenario=sc,gap=g,mode=m,law=k,seed=seed,branch=direction,
                                     width=width,meaningful=int(m!="Exchange"),magnitude=np.linalg.norm(pred),
                                     cosine=float(pred@vec)/max(np.linalg.norm(pred),1.e-30),
                                     relative=np.linalg.norm(pred-true)/np.linalg.norm(true),
                                     ratio=np.linalg.norm(pred)/np.linalg.norm(true)))
            best=min(score,key=lambda r:r['error'])
            print(g,m,sc,best["arm"],round(best["error"],5),round(time.time()-start,2),flush=True)
    table(root/f"pairs{i}.csv",rows)
    table(root/f"direction{i}.csv",perf)


@torch.no_grad()
def run(home,root,i,t,device):
    assert t==8
    torch.set_num_threads(3 if device=="cpu"else 1)
    args=home,root,i,t,device,8 if device=="cpu"else 16
    pairs(*args)
    detail(*args)
    print("end",i,flush=True)


if __name__=="__main__":
    root,home,slot,total,device=sys.argv[1:]
    run(Path(home),Path(root),int(slot),int(total),device)
