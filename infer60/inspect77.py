"""Post-score direction limits. These use target labels. Never deploy as estimators."""
from pathlib import Path
from collections import defaultdict
import torch,sys,numpy as np
from . import score77,score76,route77,exterior77 as e
from .registry import ar,SLOTS,table,TICKS
from .report import read
from .report69 import archive
from .screen77 import KEYS
from reach53.budget import configure
KEY="19a3476792f2b5ec6506d1f96c9a8abbe2bb6b62d7c8f8c145f297e83daf2325"


def norm(x):return x.square().mean(-1).sqrt()


def center(x):return x-x.mean(-1,True)


def inspect(y,a,fields,w):
    # y (example,time,16), a (example,time), fields (example,time,layout,expert,16)
    i=torch.arange(len(y),device=y.device)[:,None]
    j=torch.arange(y.size(1),device=y.device)[None,:]
    z=center(y)
    f=center(fields)
    primary=f[i,j,a,0]
    b=norm(z)
    scale=(b*w).sum()
    tiny=1.e-70
    def score(q):return float((q*w).sum()/scale)
    def ray(pred):
        amp=norm(pred)
        dot=(pred*z).mean(-1)
        projected=dot/amp.clamp_min(tiny)
        return (b.square()-projected.relu().square()).clamp_min(0.).sqrt()
    reach=norm(z-primary)
    cur=norm(f[:,:,:,0]-z[:,:,None])
    losses=norm(f-z[:,:,None,None])
    per=losses[i,j,a]
    assert torch.allclose(reach,per[...,0])
    # Minimize the actual objective over a single global nonnegative
    # scale. Use the monotone right derivative to allow kinks.
    c=(z*primary).mean(-1)
    p=primary.square().mean(-1)
    lo,hi=p.new_tensor(0.),p.new_tensor(1024.)
    for _ in range(72):
        mid=.5*(lo+hi)
        d=norm(z-mid*primary)
        grad=torch.where(d>tiny,(mid*p-c)/d.clamp_min(tiny),p.sqrt())
        smaller=(grad*w).sum()<0.
        lo,hi=torch.where(smaller,mid,lo),torch.where(smaller,hi,mid)
    alpha=float(lo)
    gerr=norm(z-alpha*primary)
    align=float((w*c).sum()/((w*b.square()).sum()*(w*p).sum()).sqrt().clamp_min(tiny))
    nz=(b>tiny).double()
    num=(w*nz).sum()
    # A label-aware oracle using an entire layout option, then the
    # best expert, and then all combinations.
    same=score(per.min(-1).values)
    other=score(cur.min(-1).values)
    full=score(losses.amin((-1,-2)))
    signed=score((b.square()-c.square()/p.clamp_min(tiny)).clamp_min(0.).sqrt())
    shrink=score(norm(z-primary*(c/p.clamp_min(tiny)).clamp(0.,1.)[...,None]))
    floor=score(ray(primary))
    current=score(reach)
    fixed=float((cur*w[...,None]).sum((0,1)).amin()/scale)
    assert full<=min(other,same)+1.e-8 and other<=min(fixed,current)+1.e-8
    assert signed<=floor+1.e-8 and floor<=score(gerr)+1.e-8
    assert floor<=shrink+1.e-8 and shrink<=min(1.,current)+1.e-8
    assert score(gerr)<=min(1.,current)+1.e-8
    return dict(actual=current,alignment=align,size=score(norm(primary)),nonzero=float(num/w.sum()/z.shape[1]),
       direction=float((w*(c>0.)).sum()/num),alpha=alpha,global_scale=score(gerr),one_shrink=shrink,
       free_amplitude=floor,free_sign=signed,pick_layout=other,pick_reader=same,pick_both=full,
       fixed=fixed,uniform=score(cur.mean(-1)),raw_ratio=float((w*norm(y-fields[i,j,a,0])).sum()/(w*norm(y)).sum()))

@torch.no_grad()
def run(home,i,dest):
    configure()
    out=[]
    asgpu=lambda v:torch.as_tensor(v,device="cuda")
    for group,key in [("field",KEY),*KEYS.items()]:
        mod=score77 if key==KEY else score76
        db,tr,c=mod.db,mod.tr,mod.c
        book,order,pred=mod.card(home,group,key)
        for t in TICKS:
            for p,d,g in db.plans(group):
                label=db.label(p,d,g)
                values=lambda k:asgpu(db.data(home,group,book,p,d,g,k))
                y=values("answer")
                w=y.new_ones((len(y),1))
                if p=="Vortex":w[:80]*=.5
                act=asgpu(tr.archive(home,i,t,label,order)["action"][...,0]).long()
                field=asgpu(tr.archive(home,i,t,label,pred)["field"])
                def line(reader,policy,action,cand):
                    data=inspect(y,action,cand,w)
                    out.append(dict(record=p,gap=g,clock=t,reader=reader,policy=policy,slot=i,
                                    nreader=cand.size(-2),**data))
                line(c.READERS[0],c.ACTIONS[0],act,field)
                for r in ("H53","AKR","Trace"):
                    k=c.READERS.index(r)
                    u=field.clone()
                    u[...,0,:],u[...,k,:]=field[...,k,:],field[...,0,:]
                    line(r,c.ACTIONS[0],act,u)
                if key!=KEY:
                    net=score76.c.old.build(home,i,t,"read")[0]
                    h,x,extra=map(values,("history","pilot","extra"))
                    hist=e.history(g,h,net)
                    a=e.decision(g,x,hist)[...,0].argmin(-1)
                    z=[]
                    for j in range(3):
                        q=torch.cat((x,extra[:,:,j]),-1)
                        cand=e.current(g,j,q,net,hist)
                        z.append(e.response(j,cand,hist)[...,1,:])
                    z=torch.stack(z,2)
                    line("Hard77","Pair77",a,torch.cat((z[...,None,:],field),-2))
                print("complete",i,t,p,g,flush=True)
    table(dest/f"unit{i}.csv",out)
    print("end",i,flush=True)


def collect(home,dest):
    groups=defaultdict(list)
    files=[]
    for i in SLOTS:
        files.append(f"unit{i}.csv")
        for r in read(dest/files[-1]):
            ident=tuple(r[k]for k in ("record","gap","clock","reader","policy","nreader"))
            groups[ident].append(r)
    out=[]
    for labels,rows in groups.items():
        assert {int(r["slot"])for r in rows}==set(SLOTS)and len(rows)==8
        head=("record","gap","clock","reader","policy","nreader")
        average={k:np.mean([float(r[k])for r in rows])for k in rows[0]if k not in (*head,"slot")}
        row=dict(zip(head,labels))
        out.append(dict(**row,**average))
        if labels[1:4]==("14","fixed","Hard77"):
            print(labels[0],*[round(v,6)for v in average.values()])
    print(*average.keys())
    table(dest/"limits.csv",out)
    archive(home,dest,files+["limits.csv"],"inspect77_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(stage))
    else:run(Path(path),int(slot),Path(stage))
