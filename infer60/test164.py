"""H164 after the H162 verdict. Observations drive all estimates separately."""
from pathlib import Path
import sys,torch,numpy as np
from . import state164 as m,audit163 as a,report150 as r
from .registry import ar,save,table
from .design80 import ctr,rms
from .report69 import archive
D=a.D
p=a.p
s=a.s
STAGE="study164a"


def get(home,k,g,i,old,doc):
    tag=p.f.out(home/p.STAGE,k,g,"time",i)
    return torch.cat([s.gpu(p.read(home,old,k,g,"time",i)["pred"]),s.gpu(
           s.checked(tag,doc["predictions"][tag.name])[0]["pred"])],2)


def summarize(k,g,home,v,d,y,slot,anchors):
    ev=lambda x:float(rms(y-x).sum()/rms(y).sum())
    rows=[]
    for key,ref in anchors.items():
        item,raw,w,t,prob,spread=m.recover(v,d,ref)
        record=dict(panel=k,gap=g,slot=slot,reference=key,previous=ev(ref),updated=ev(item),
              raw=ev(raw),weight=float(w.mean()),accepted=int((w>.5).sum()),disagreement=float(spread.mean()),
              shifted=ev(ctr(ref+w[...,None]*(-raw-ref))),residual_min=float((rms(y[:,:,None]-v).min(2)[0]).sum()/rms(y).sum()),
              **{"mean_"+name:x for name,x in zip(m.STATS,t.mean((0,1)).tolist())})
        rows.append(record)
    return rows


@torch.no_grad()
def run(root,home,index):
    t0=p.f.b.timecheck()
    doc,old,names=s.locked(home,a.LOCK)
    k=D.PARTS[index]
    keep=("Lens160","Trans_Attention117","Trans_Branch118","Legacy_Trace","Legacy_AKR","Kernel_Short","Trans_Relay145",
          "Current_NoSign145","Frozen_H53","Legacy_Memory","All_StaticGated","Legacy_Adaptive","Anchor160")
    rows=[]
    modes=[]
    for g in D.GAPS:
        h,q=D.get(home,k,g)
        file=root/f"{k}_{g}.npz"
        v,d=m.build(h,q,g)
        assert v.shape==(30,10,60,16)and d.shape==(30,10,60,len(m.STATS))
        if g==14:
            altered=q.clone()
            altered[:,1:]=-4.3*altered[:,1:]+.2
            reduced=m.build(h,altered,g)
            # Alter all fifth windows and check strictly historical initialization.
            bad=h.clone()
            bad[:,m.geometry(g,3,h.device)[0][3248:]]*=2.
            torch.testing.assert_close(m.start(h,g),m.start(bad,g))
            for x,z in zip(reduced,(v,d)):
                torch.testing.assert_close(x[:,:1],z[:,:1],atol=1.e-10,rtol=1.e-9)
        sha=save(file,v=v.cpu().numpy(),d=d.cpu().numpy())
        ar.put(file.with_suffix(".json"),dict(panel=k,g=g,sha=sha,source=a.LOCK))
        y=ctr(s.gpu(s.truth(home,k,g)))
        for i in range(8):
            x=get(home,k,g,i,old,doc)
            rows.extend(summarize(k,g,home,v,d,y,i,{j:x[:,:,names.index(j)]for j in keep}))
        t=d.mean((0,1))
        for j in range(v.size(2)):
            modes.append(dict(panel=k,gap=g,grid=m.BANDS[j//len(m.SOLVERS)],law=m.SOLVERS[j%len(m.SOLVERS)],
                error=float(rms(y-v[:,:,j]).sum()/rms(y).sum()),**dict(zip(m.STATS,t[j].tolist()))))
        rec=rows[-len(keep)+1]
        print(k,g,round(rec["previous"],5),round(rec["updated"],6),round(rec["raw"],5),round(rec["weight"],5),
           round(rec["residual_min"],6),round(p.f.b.clock("cuda")-t0,2),flush=True)
    table(root/f"rows{index}.csv",rows)
    table(root/f"modes{index}.csv",modes)
    print("end",index,flush=True)


def summary(root,home):
    rows=[v for i in range(8)for v in r.read(root/f"rows{i}.csv")]
    modes=[v for i in range(8)for v in r.read(root/f"modes{i}.csv")]
    table(root/"panels.csv",rows)
    table(root/"modes.csv",modes)
    report=[]
    for g in D.GAPS:
        for key in dict.fromkeys(v["reference"]for v in rows):
            for panel in ("Common",*D.PARTS):
                selected=[v for v in rows if v["reference"]==key and int(v["gap"])==g and
                          (panel=="Common"or v["panel"]==panel)]
                assert len(selected)==(64 if panel=="Common"else 8)
                metrics={k:np.mean([float(v[k])for v in selected])for k in list(rows[0])[4:]}
                report.append(dict(gap=g,panel=panel,reference=key,**metrics))
                if (key=="Trans_Attention117"or panel=="Common")and g==14:
                    print(panel,key,*[round(z,6)for z in list(metrics.values())[:5]])
    table(root/"averages.csv",report)
    archive(home,root,["averages.csv","modes.csv","panels.csv"],"pack164_")


if __name__=="__main__":
    job,path,i=sys.argv[1:]
    if i=="summary":summary(Path(job),Path(path))
    else:run(Path(job),Path(path),int(i))
