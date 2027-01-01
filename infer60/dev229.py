"""H229. Cross-fitted comparisons on the opened development panels only."""
from . import stack218 as model,panel217 as p,bank228 as g
from .registry import ar,table,save
from .report69 import archive
from .design80 import rms,ctr
from pathlib import Path
import sys,torch,numpy as np
# H173 halves never split. Hold out corresponding H204 physics when possible.
SPLITS=((8,12,16,20),(9,13,17),(10,14,18,23),(11,15,19,22),(0,6),(1,21),(2,4),(3,5))
assert sorted(j for group in SPLITS for j in group)==[j for j in range(24)if j!=7]


def run(root,home,i,steps):
    p.d.a.p.b.timecheck()
    torch.backends.cuda.matmul.allow_tf32=False
    dat,y,l,extra=g.dataset(home)
    print("loaded",i,y.shape,flush=True)
    src=model.getinputs(dat,y)
    val=torch.isin(l,torch.tensor(SPLITS[i],device=y.device))
    res=[]
    records=[]
    seed=22911+i
    nets=[]
    for name in model.MODES:
        head,log=model.train(name,src,~val,seed,steps)
        nets.append(head)
        print("fit",name,log,flush=True)
        records.append(dict(fold=i,mode=name,**log))
    for ablated in (False,True):
        a,b,c,d,e=[v[val]for v in dat]
        if ablated:c[:,p.LEG]=False
        d0=(a,b,c,d,e)
        pred,labels,s=g.compose(d0,{k:v[val] for k,v in extra.items()},nets)
        assert pred.isfinite().all()
        for j in SPLITS[i]:
            sel=l[val]==j
            raw=pred[sel]
            z=y[val][sel]
            names=[*labels,*("only_"+t for t in p.TYPES)]
            v=torch.cat([raw,b[sel]],1)
            loss=rms(ctr(v)-ctr(z[:,None]))
            rate=loss.sum(0)/rms(ctr(z)).sum()
            gain=(rms(v-z[:,None])).sum(0)/rms(z).sum()
            key=p.d.r.SUBJECTS[j]
            for method,m in enumerate(names):
                if ablated and m=="only_Prior":continue
                res.append(dict(fold=i,panel=key,model=m,mask=int(ablated),ratio=float(rate[method]),
                                full=float(gain[method]),count=len(z),steps=steps,
                                cover=float((rms(ctr(v[:,method]-z))<=s[sel,0]).double().mean()) if m=="Screened"else "",
                                cost=float(s[sel,0].mean()),admit=float(s[sel,9].mean()),flow=float(s[sel,4].mean()),
                                abstain=float(s[sel,2].mean())))
            top=int(rate[:len(labels)].argmin())
            print("scored",key,int(ablated)," ".join("%.4g"%rate[labels.index(t)]for t in ("Screened","Direct","Rank","FullBoundary","Physical","Fallback","Guarded")),names[top],round(float(rate[top]),6))
    table(root/f"fit{i}.csv",records)
    table(root/f"score{i}.csv",res)
    print("end",i,flush=True)


def seal(root,home):
    read=p.d.a.report.read
    fit=[v for i in range(8)for v in read(root/f"fit{i}.csv")]
    rows=[v for i in range(8)for v in read(root/f"score{i}.csv")]
    labels=list(dict.fromkeys(r["model"]for r in rows if not r["model"].startswith("only_")))
    assert len(fit)==24 and len(rows)==23*(2*(len(labels)+p.M)-1)
    table(root/"fit.csv",fit)
    table(root/"score.csv",rows)
    for mask in ("0","1"):
        t=[x for x in rows if x["mask"]==mask]
        names=labels
        for key,ids in [("sim",range(7)),("smooth",range(8,16)),("other",range(16,24)),("all",range(24))]:
            parts=[p.d.r.SUBJECTS[j]for j in ids]
            rate={name:np.mean([float(v["ratio"])for v in t if v["model"]==name and v["panel"]in parts])for name in names}
            print(mask,key," ".join("%s=%.4g"%(k,rate[k])for k in ("Screened","Direct","Rank","FullBoundary","Physical","Fallback","Guarded")),
                  sorted((round(v,5),k)for k,v in rate.items())[:3])
    archive(home,root,["fit.csv","score.csv"],"pack229_")


if __name__=="__main__":
    folder,home,i,*opts=sys.argv[1:]
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i),int(opts[0]))
