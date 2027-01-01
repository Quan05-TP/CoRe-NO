"""H211. Complete the same bank on the open development records.
Only files from H193, H204 and H173 are reachable from this driver.
"""
import torch,sys,numpy as np
from pathlib import Path
from . import dev202 as d,dev205 as a,predict207 as w,predict209 as v,predict210 as b
from .registry import ar,table,save
from .report69 import archive
NAMES={"base":w.NAMES,"kernel":v.NAMES,"fine":b.NAMES,"frozen":a.p.OLD.NAMES}
SUBJECTS=(*a.p.SIMULATED,*[p+str(j)for j in (0,1)for p in d.old.PARTS],*a.d.CASES)


def cases(home,i):
    yield from d.cases(home,i)
    h,q,y,_=a.get(home,i)
    yield i+16,a.d.CASES[i],h,q,lambda:y


@torch.no_grad()
def run(root,home,i):
    a.p.b.timecheck()
    tick=lambda:a.p.b.clock("cuda")
    rows=[]
    for j,p,h,q,truth in cases(home,i):
        assert p==SUBJECTS[j]
        keys=("kernel","base","frozen","fine")if j<16 else ("fine",)
        for key in keys:
            path=root/f"{key}{j}.npz"
            errors=[]
            t0=tick()
            if key=="frozen":
                z,s,t,weight,flag=a.p.prev.safe(h,q,errors,0)
                extra=dict(narrow=s,wide=t,weight=weight)
            else:
                module=dict(base=w,kernel=v,fine=b)[key]
                z,s,flag=module.safe(h,q,128,errors)
                extra=dict(info=s)
            sec=tick()-t0
            item={k:x.cpu().numpy()for k,x in dict(pred=z,valid=flag,**extra).items()}
            sha=save(path,**item)
            rows.append(dict(panel=p,slot=i,part=j,branch=key,seconds=sec,count=len(h),failures=len(errors),sha=sha))
            print("ready",p,key,len(h),len(errors),round(sec,2),flush=True)
    table(root/f"cost{i}.csv",rows)
    print("end",i,flush=True)


def summary(root,home):
    rows=[v for j in range(8)for v in a.report.read(root/f"cost{j}.csv")]
    assert len(rows)==72
    for v in rows:
        assert ar.stamp(root/(v["branch"]+v["part"]+".npz"))==v["sha"]
    table(root/"cost.csv",rows)
    print("failures",sum(int(v["failures"])for v in rows),flush=True)
    archive(home,root,["cost.csv"],"pack211_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
