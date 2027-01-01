"""H236. Paired closed-record inference, including reselection on every draw."""
from pathlib import Path
from . import score235 as s,bank232 as z,report150 as rep
from .registry import ar,save,table,SLOTS
from .report69 import archive
import sys,numpy as np,torch
TRIALS=10000
SEED=23621547
BATCH=250
STAGE="boot236a"
LOCK="0c01dcea128974bdda114348a9d74468dbbc7926fa84bb46b4b41f4c6a499462"
JOBS=tuple((j,c,m) for m in s.METRICS for c in s.CLK for j in range(5))


def observed(home,q,doc,k,clk):
    f=s.file(home/s.STAGE,k,clk)
    arr,v=z.checked(f,doc["files"][f.name])
    assert v["lock"]==s.LOCK and v["panel"]==k and v["clock"]==clk
    return v["names"],s.gpu(arr["cube"][:,q]),s.gpu(arr["base"][q])


def replacement(gen,n):
    return gen.multinomial(n,np.full(n,1./n),size=TRIALS)


def draw(home,doc,q,clk,metric):
    group=s.SETS[q]
    a0=s.gpu(replacement(np.random.default_rng(SEED),8))/8.
    x=[]
    seeds=[]
    names=None
    for j,k in enumerate(group):
        labels,z0,v=observed(home,s.METRICS.index(metric),doc,k,clk)
        if names is None:names=labels
        assert names==labels
        # Preserve ordinals within publisher regimes and across public
        # panels. Keep simulations independent by intervention.
        gen=np.random.default_rng(SEED+(3 if q<3 else 5 if q==3 else 17+j))
        counts=(67,67,66)if q<3 else(256,)
        sample=s.gpu(np.concatenate([replacement(gen,n)for n in counts],1))
        assert sample.size(1)==len(v)and sample.sum(1).eq(len(v)).all()
        avg=z0.sum(1)/v.sum()
        seeds.append(avg)
        rows=[avg.mean(0,keepdim=True)]
        first=z0.transpose(0,1).reshape(len(v),-1)
        for i,w in enumerate(sample.split(BATCH)):
            den=w@v
            totals=(w@first).reshape(-1,8,len(names))
            t=a0[i*BATCH:i*BATCH+len(w)]
            ratio=torch.bmm(t[:,None,:],totals)[:,0]/torch.where(den>0,den,torch.nan)[:,None]
            if i==0 or i==TRIALS//BATCH-1:
                direct=(z0*w[0][None,:,None]*t[0,:,None,None]).sum((0,1))/den[0].clamp_min(1.e-70)
                if den[0]>0:torch.testing.assert_close(ratio[0],direct,rtol=1.e-11,atol=1.e-12)
            rows.append(ratio)
        x.append(torch.cat(rows))
    return names,torch.stack(x,1),torch.stack(seeds,1)


def one(home,doc,index):
    q,clk,m=JOBS[index]
    label=dict(group=q,clock=clk,metric=m)
    names,v,z0=draw(home,doc,q,clk,m)
    ok=v.isfinite().flatten(1).all(1)
    assert ok[0]and ok.sum()>1
    a=v[ok]
    macro=a.mean(1)
    pos=names.index(s.PRIMARY)
    results=[]
    tables=[]
    pts=[]
    def emit(pool,panel,method,b,our,alpha):
        dx=(b-our).cpu().numpy()
        lo,hi=np.quantile(dx[1:],[alpha,1.-alpha])
        results.append(dict(**label,pool=pool,panel=panel,best=method,ours=float(our[0]),other=float(b[0]),
                 gain=dx[0],low=lo,high=hi,alpha=alpha,undefined=int((~ok).sum()),
                 better=np.mean(dx[1:]>0.),passed=int(lo>0.)))
    for family,idx in s.groups(names).items():
        b0=torch.tensor(idx,dtype=torch.long,device="cuda")
        assert pos not in idx and len(set(idx))==len(idx)
        best,token=a.index_select(2,b0).min(2)
        common,tok=macro.index_select(1,b0).min(1)
        emit(family,"Common",names[idx[int(tok[0])]],common,macro[:,pos],.025)
        emit(family,"Separate","variable",best.mean(1),macro[:,pos],.025)
        for j,k in enumerate(s.SETS[q]):
            emit(family,k,names[idx[int(token[0,j])]],best[:,j],a[:,j,pos],.025/len(s.SETS[q]))
    tests=tuple(dict.fromkeys((*s.MATCH,*s.MECH,"Legacy_AKR","Legacy_Trace","Lens_H53",s.H185,
              "frozen_NoAdapt185","frozen_Skip185","kernel_Flat","nonlinear_Moving","fine_PRESS",
              "base_PRESS","spectral_Joint","oblique_Correct","RankLoss","SoftPrior","Margin","Slope")))
    for k in tests:
        if k not in names:continue
        i=names.index(k)
        emit("single","Common",k,macro[:,i],macro[:,pos],.025)
        for j,key in enumerate(s.SETS[q]):emit("single",key,k,a[:,j,i],a[:,j,pos],.025/len(s.SETS[q]))
    zz=z0.mean(1)
    point=macro[0].cpu().numpy()
    slots=zz.cpu().numpy()
    for h,tag in enumerate(names):
        tables.append(dict(**label,method=tag,rank=1+int((point<point[h]).sum()),error=point[h],
                std=slots[:,h].std(ddof=1),low_seed=slots[:,h].min(),high_seed=slots[:,h].max()))
    for i in SLOTS:
        for j,k in enumerate((*s.SETS[q],"Common")):
            row=(z0[i,j]if j<len(s.SETS[q])else zz[i]).cpu().numpy()
            d=dict(**label,slot=i,panel=k,error=row[pos])
            for group,ids in s.groups(names).items():
                win=ids[np.argmin(row[ids])]
                d[group]=names[win]
                d[group+"_error"]=row[win]
            pts.append(d)
    return results,tables,pts


def paths(root,i):
    return [root/f"{f}{i}.csv"for f in ("compare","macro","seed")]


def lock(home):
    doc=z.load(home/s.STAGE,LOCK)
    assert doc["decision"]==s.LOCK and tuple(doc["controls"])==s.CONTROL
    return doc


@torch.no_grad()
def run(root,home,i):
    z.p.b.timecheck()
    doc=lock(home)
    for index in range(i,len(JOBS),8):
        dest=paths(root,index)
        if not all(v.exists()for v in dest):
            values=one(home,doc,index)
            for path,rows in zip(dest,values):table(path,rows)
            for r in values[0]:
                if r["pool"]in ("all","classic","matched")and r["panel"]=="Common":
                    print(index,JOBS[index],r["pool"],r["best"],"%.6g %.6g [%+.5g,%+.5g]"%(
                        r["ours"],r["other"],r["low"],r["high"]),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    doc=lock(home)
    out=[]
    for idx,key in enumerate(("compare","macro","seed")):
        rows=[r for i in range(len(JOBS))for r in rep.read(paths(root,i)[idx])]
        table(root/(key+".csv"),rows)
        out.append(key+".csv")
        if idx==0:
            check=rows
    decisions=[]
    for q in range(5):
        for pool in ("all","expanded","classic","matched","direct","engines"):
            for c in s.CLK:
                rows=[r for r in check if r["group"]==str(q)and r["pool"]==pool and r["clock"]==c and r["metric"]=="shape"]
                assert len(rows)==2+len(s.SETS[q])
                a,b=rows[:2]
                assert a["panel"]=="Common"and b["panel"]=="Separate"
                records=rows[2:]
                d=dict(group=q,pool=pool,clock=c,common=a["best"],ours=a["ours"],alternative=a["other"],
                       separate=b["other"],common_pass=a["passed"],separate_pass=b["passed"],
                       above=sum(float(r["gain"])>0 for r in records),significant=sum(int(r["passed"])for r in records),
                       panels=len(records),all_pass=int(all(int(r["passed"])for r in rows)))
                decisions.append(d)
                if c=="fixed" and pool in ("matched","classic","all"):
                    print(q,pool,"%.6g %.6g %.6g"%(float(a["ours"]),float(a["other"]),float(b["other"])),
                         d["above"],d["significant"],d["all_pass"],flush=True)
    table(root/"decisions.csv",decisions)
    out.append("decisions.csv")
    ar.put(root/"sealed.json",dict(scores=LOCK,seed=SEED,reps=TRIALS,files={k:ar.stamp(root/k)for k in out}))
    print("undefined",max(int(r["undefined"])for r in check))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json",*out],"pack236_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
