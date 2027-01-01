"""H250. Open synthetic development summaries and audit of the input path."""
from . import features249 as f
from .registry import ar,table
from .report69 import archive
from .design80 import ctr,rms
from pathlib import Path
import torch,numpy as np,sys
STAGE="probe250a"


def gather(home,i,j):
    k=f"Dev{i}_{j}"
    h,q,y=f.a.source(home,k,i,True)
    data=f.read(home,k,i)
    raw=ctr(y.flatten(0,1))@f.r.dct(q.device).T
    return h,q,data,raw


def audit(h,q,mod,func,key):
    def call(x,y):
        (z,t,v),_=mod.compute(x,y,key,func)
        assert v.all()
        return z,t
    out=call(h,q)
    alt=q.clone()
    alt[:,1]=q[:,0]*.9
    ch=call(h,alt)
    rev=call(h,q.flip(1))
    iso=call(h[:1],q[:1])
    ans={}
    for t,s0,s1,s2,prefix in zip(out,ch,rev,iso,("pred","info")):
        for name,x,y in (("change",t[:,0],s0[:,0]),("swap",t,s1.flip(1)),("solo",t[:1],s2)):
            diff=(x-y).abs()/(1.e-9+x.abs())
            ans[prefix+"_"+name]=float(diff.amax())
            ans["abs_"+prefix+"_"+name]=float((x-y).abs().amax())
    return ans


def measure(home,i):
    dev=[gather(home,i,j)for j in (24,25)]
    z=torch.cat([v["z"].double()*v["scale"][:,None,None]for h,q,v,y in dev])
    y=torch.cat([y for h,q,v,y in dev])
    norm=lambda v:torch.linalg.vector_norm(v,dim=-1)*.25
    den=norm(y).sum()
    err=norm(z-y[:,None])
    scores=err.sum(0)/den
    stats=[]
    for j,name in enumerate(f.NAMES):
        stats.append(dict(panel=f.a.data.GROUPS[i],method=name,n=len(y),error=float(scores[j]),
            amp=float(norm(z[:,j]).sum()/den),single=int((err.argmin(1)==j).sum())))
    print("dev",i,f.a.data.GROUPS[i],"best",f.NAMES[int(scores.argmin())],float(scores.min()),
        "posterior",float(scores[f.NAMES.index("delay_Posterior")]),"oracle",float(err.amin(1).sum()/den),flush=True)
    return stats,dev[0][:2]


@torch.no_grad()
def run(root,home,i):
    f.a.d.b.timecheck()
    rows,inputs=measure(home,i)
    h,q=[z[:5]for z in inputs]
    audits=[]
    for mod in (f.a,f.b):
        for key,func in zip(mod.BRANCHES,mod.METHODS):
            rec=audit(h,q,mod,func,key)
            audits.append(dict(panel=f.a.data.GROUPS[i],source=key,**rec))
    table(root/f"dev{i}.csv",rows)
    table(root/f"audit{i}.csv",audits)
    print("end",i,flush=True)


def seal(root,home):
    vals=[]
    for name in ("dev","audit"):
        rows=[v for i in range(8)for v in f.a.rep.read(root/f"{name}{i}.csv")]
        table(root/f"{name}.csv",rows)
        vals.append(rows)
    for key in f.TYPES:
        data=[r for r in vals[1]if r["source"]==key]
        print("audit",key,*["%.3g"%max(float(r[n])for r in data)for n in (
          "abs_pred_change","abs_pred_swap","abs_pred_solo","abs_info_change","abs_info_swap","abs_info_solo")])
    for t in (*f.TYPES,"all"):
        avg={name:np.mean([float(v["error"])for v in vals[0]if v["method"]==name])for name in f.NAMES if name.startswith(t+"_")or t=="all"}
        print(t,min(avg,key=avg.get),min(avg.values()))
    archive(home,root,["dev.csv","audit.csv"],"pack250_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
