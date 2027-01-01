"""Does the travel-time model predict losses caused by withholding a receiver block?"""
from pathlib import Path
import sys,time,math,numpy as np,torch
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
from . import conic426 as c,locus425 as a,geo434 as g,iter436 as it
ROOT="probe451a"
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
    for k in [0,1,2,3,4]:
        # 0: reference, 1-4: mask variants. Nominal ring rotation changes by slot.
        idx=torch.arange(32,device="cuda")
        h=(idx-i*4)%32
        keep=[idx>=0,h>=8,h%4!=0,h>=16,h%2!=0][k]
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
            rows.append(dict(slot=i,layout=k,steps=n,receivers=int(keep.sum()),relative=float(err[j].mean()),
                central=float(rel[j].mean()),delta=float((err[j]-reference[j]).mean())))
        costs.append(values)
        print(i,k,np.round(err.mean(1).cpu().numpy(),5),round(tick()-t,2),flush=True)
    sha=save(root/f"p{i}.npz",err=torch.stack(costs).cpu().numpy())
    ar.put(root/f"r{i}.json",dict(rows=rows,sha=sha))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[ar.get(root/f"r{i}.json")for i in range(4)]
    for i,r in enumerate(rows):assert ar.stamp(root/f"p{i}.npz")==r["sha"]
    table(root/"masks.csv",[u for r in rows for u in r["rows"]])
    ar.put(root/"sealed.json",dict(training=c.LOCK,screen=g.LOCK,scores=ar.stamp(root/"masks.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["masks.csv","sealed.json"],"pack451_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
