"""Does the travel-time model predict losses caused by withholding a receiver block?"""
from pathlib import Path
import sys,time,math,numpy as np,torch
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
from . import conic426 as c,locus425 as a,geo434 as g,iter436 as it
ROOT="sweep452a"
class Model(it.Map):
    def __init__(self,home):
        self.pack=tuple(torch.cat(x)for x in zip(*[c.get(home,j)for j in range(4)]))
        self.w=None
        self.power()
        self.full=self.step
    def take(self,keep):
        self.keep=keep
        self.step=self.full
    def filter(self,y):
        return y if not hasattr(self,"keep")else y*self.keep[None,:,None]
def run(root,home,i):
    t=tick()
    m=Model(home)
    x,y=g.load(home,"val")
    target=x.flatten(1)
    res=y-torch.cat([m.forward(q)for q in x.split(20)])
    print("calibration",i,float(res.norm()/y.norm()),flush=True)
    rows=[];costs=[]
    for k in range(16):
        # Distinct phase for every contiguous block and both fixed receiver counts.
        idx=torch.arange(32,device="cuda")
        phase=i*8+k%8
        h=(idx-phase)%32
        keep=(h>=16)if k<8 else (h>=8)
        m.take(keep)
        out=[]
        for w in y.split(19):
            out.append(torch.stack([u for _,u,_ in m.solve(w,(64,128,256),.0003)]))
        est=torch.cat(out,1)
        err=(est-target[None]).norm(dim=-1)/target.norm(dim=-1)
        cm=x[:,32:96,32:96].flatten(1)
        ce=est.view(3,len(y),128,128)[:,:,32:96,32:96].flatten(2)
        rel=(ce-cm[None]).norm(dim=-1)/cm.norm(dim=-1).clamp_min(.0001)
        values=torch.stack([err,rel],-1)
        if k==0:reference=err
        for j,n in enumerate((64,128,256)):
            rows.append(dict(slot=i,layout=k,phase=phase,steps=n,receivers=int(keep.sum()),relative=float(err[j].mean()),
                central=float(rel[j].mean()),delta_first_in_slot=float((err[j]-reference[j]).mean())))
        costs.append(values)
        print(i,k,np.round(err.mean(1).cpu().numpy(),5),round(tick()-t,2),flush=True)
    sha=save(root/f"p{i}.npz",err=torch.stack(costs).cpu().numpy())
    ar.put(root/f"r{i}.json",dict(rows=rows,sha=sha))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[ar.get(root/f"r{i}.json")for i in range(4)]
    for i,r in enumerate(rows):assert ar.stamp(root/f"p{i}.npz")==r["sha"]
    vals=[u for r in rows for u in r["rows"]]
    table(root/"masks.csv",vals)
    for n in (16,24):
        sel=[q for q in vals if q["steps"]==256 and q["receivers"]==n]
        for name in ("relative","central"):
            t=[q[name]for q in sel]
            print(n,name,np.round([np.min(t),np.mean(t),np.max(t)],6),sel[np.argmin(t)]["phase"])
    ar.put(root/"sealed.json",dict(training=c.LOCK,screen=g.LOCK,scores=ar.stamp(root/"masks.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["masks.csv","sealed.json"],"pack452_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
