"""Post-score H78 attribution. No selection, calibration or tuning on test data."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
import torch
from . import score78 as s, inspect77 as oracle
from .registry import table, TICKS, SLOTS
from .report import read
from .report69 import archive
from reach53.budget import configure

c=s.c
norm,center=oracle.norm,oracle.center


def geometry(hx,x):
    # Double precision SVD per episode, using only acquired rows.
    # Modes below cutoff are treated as numerically unconstrained.
    _,sig,v=torch.linalg.svd(hx,full_matrices=False)
    use=sig>1.e-10*sig[:,:1]
    coef=x@v.transpose(-2,-1)
    residual=x-(coef*use[:,None])@v
    relative=residual.norm(dim=-1)/x.norm(dim=-1).clamp_min(1.e-40)
    lev=(coef.square()*(sig.square()/(sig.square()+.06))[:,None]).sum(-1)
    bound=(x.square().sum(-1)-lev).clamp_min(0.).sqrt()/x.norm(dim=-1).clamp_min(1.e-40)
    assert relative.max()<1.+1.e-8 and (relative-bound).max()<1.e-8
    rank=use.sum(-1,True).expand(-1,x.size(1))
    return relative,bound,rank.double()


def aperture(h,free,extra,g):
    hist=c.m.setup(g,h)
    values=[]
    for j in range(3):
        q=torch.cat((free,extra[:,:,j]),-1)
        x=c.m.bases(c.m.encode(g,j,q)[0])
        pairs=hist[0][j][0]
        z=[value for a,b in zip(pairs,x)for value in geometry(a,b)]
        values.append(torch.stack(z,-1))
    return torch.stack(values,2)


def snapshot(y,a,f,z,w):
    i=torch.arange(len(y),device=y.device)[:,None]
    j=torch.arange(y.size(1),device=y.device)[None,:]
    v=z[i,j,a]
    fields=f[i,j,a]
    b=norm(center(y))
    den=(w*b).sum()
    measure=lambda u:float((w*u).sum()/(w.sum()*b.shape[-1]))
    def fit(name):
        return float((w*norm(center(fields[...,c.READERS.index(name),:]-y))).sum()/den)
    def pick(id):
        return float((w*norm(center(f[:,:,id,0,:]-y))).sum()/den)
    error=norm(center(f[:,:,:,0,:]-y[:,:,None,:]))
    best=float((w*error.min(-1).values).sum()/den)
    row=dict(local=measure(v[...,0]),local_bound=measure(v[...,1]),local_rank=measure(v[...,2]),
             joint=measure(v[...,3]),joint_bound=measure(v[...,4]),joint_rank=measure(v[...,5]))
    for m in ("Impulse","NoOperator","NoBlocks","Hard77","H53","Trace","AKR","LocalRidge","CoupledRidge"):
        row[m]=fit(m)
    for k,name in enumerate(c.l.LAYOUTS):
        row[name]=pick(k)
    row["best_query"]=best
    row["uniform"]=float((w*error.mean(-1)).sum()/den)
    row["best_fixed"]=min(row[m] for m in c.l.LAYOUTS)
    row["gain_over_mask"]=100.*(1.-row["Impulse"]/row["NoOperator"])
    row["gain_over_fixed"]=100.*(1.-row["Impulse"]/row["best_fixed"])
    row["gain_over_zero"]=100.*(1.-row["Impulse"])
    return row


@torch.no_grad()
def run(home,i,root,key):
    configure()
    book,order,pred=s.card(home,"field",key)
    full,parts=[],[]
    for p,d,g in s.db.plans("field"):
        label=s.db.label(p,d,g)
        def get(k):return torch.as_tensor(s.db.data(home,"field",book,p,d,g,k),device="cuda")
        y,h,u,ex=map(get,("answer","history","pilot","extra"))
        z=aperture(h,u,ex,g)
        assert z.shape==(144,8,3,6)and torch.isfinite(z).all()
        idx=torch.arange(len(y),device="cuda")
        for tick in TICKS:
            act=torch.as_tensor(s.tr.archive(home,i,tick,label,order)["action"],device="cuda").long()
            f=torch.as_tensor(s.tr.archive(home,i,tick,label,pred)["field"],device="cuda")
            a=act[...,0]
            w=y.new_ones((len(y),1))
            head=dict(slot=i,record=p,gap=g,clock=tick)
            for name,action in (("Impulse",a),("NoOperator",a),("Hard77",a),("H53",a)):
                j=c.READERS.index(name)
                fields=f if j==0 else torch.cat((f[:,:,:,j:j+1],f[:,:,:,:j],f[:,:,:,j+1:]),3)
                result=oracle.inspect(y,action,fields,w)
                full.append(dict(**head,reader=name,**result))
            # Sort trajectories inside each width x interval stratum. Keep all eight endpoints.
            av=z[idx[:,None],idx[:8][None,:],a,3].mean(1)
            pos=(idx%18)//2
            group=torch.stack([idx[pos==j]for j in range(9)])
            bins=group.gather(-1,av[group].argsort(-1)).reshape(9,4,4)
            assert torch.equal(bins.flatten().sort().values,idx)
            masks={"all":idx}
            masks.update({f"width_{b}":idx[(idx%18)//6==b]for b in range(3)})
            masks.update({f"step_{b}":idx[(idx%6)//2==b]for b in range(3)})
            masks.update({f"quartile_{q}":bins[:,q].flatten()for q in range(4)})
            for name,keep in masks.items():
                group_weight=torch.zeros_like(w)
                group_weight[keep]=1.
                result=snapshot(y,a,f,z,group_weight)
                parts.append(dict(**head,cohort=name,n=len(keep),**result))
            assert abs(full[-4]["actual"]-parts[-11]["Impulse"])<1.e-9
            print("complete",i,p,g,tick,flush=True)
    for tag,rows in (("directions",full),("spaces",parts)):table(root/f"{tag}{i}.csv",rows)
    print("end",i,flush=True)


def collect(home,root,key):
    s.card(home,"field",key)
    keep=[]
    for tag,discriminator in (("directions","reader"),("spaces","cohort")):
        head=["record","gap","clock",discriminator]
        bag=defaultdict(list)
        for i in SLOTS:
            keep.append(f"{tag}{i}.csv")
            for r in read(root/keep[-1]):bag[tuple(r[k]for k in head)].append(r)
        out=[]
        for labels,rows in bag.items():
            assert len(rows)==8 and {int(r["slot"])for r in rows}==set(SLOTS)
            average={k:np.mean([float(r[k])for r in rows])for k in rows[0]if k not in (*head,"slot")}
            assert np.isfinite(list(average.values())).all()
            out.append(dict(zip(head,labels),**average))
            if labels[1:3]==("14","fixed"):
                if labels[-1]=="Impulse":
                    cols="actual alignment size alpha global_scale free_amplitude pick_layout pick_reader pick_both"
                elif labels[-1] in ("all","quartile_0","quartile_3","width_0","width_1","width_2"):
                    cols="local joint joint_bound Impulse NoOperator Hard77 H53 AKR best_fixed best_query"
                else:continue
                print(labels[0],labels[-1],*[round(average[k],6)for k in cols.split()])
        table(root/(tag+".csv"),out)
        keep.append(tag+".csv")
    archive(home,root,keep,"diagnose78_")


if __name__=="__main__":
    stage,slot,path,key=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(stage),key)
    else:run(Path(path),int(slot),Path(stage),key)
