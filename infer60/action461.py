"""Evaluate all 16 actions with the same reconstruction after decisions are frozen."""
from pathlib import Path
import sys,torch,numpy as np
from . import layout458 as d,select460 as s,visible445 as x
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
ROOT="action461a"
def lock(home):
    src=home/s.ROOT/"sealed.json"
    v=ar.stamp(src)
    assert v==(src.parent/"published.sha").read_text().strip()
    a=ar.get(src)
    assert ar.stamp(src.parent/"private.npz")==a["private"]
    assert a["source"]["original"]==ar.stamp(home/x.ROOT/"input.json")
    return v
def run(root,home,i):
    t=tick()
    torch.backends.cuda.matmul.allow_tf32=False
    v=lock(home)
    y=x.load(home/x.ROOT)
    src=home/s.ROOT
    assert ar.stamp(src/"pilot.npz")==ar.get(src/"sealed.json")["source"]["sha"]
    with np.load(src/"pilot.npz",allow_pickle=False)as z:assert np.array_equal(z["wave"],y[:,list(d.P)].cpu().numpy())
    m=d.Map(home)
    rows=[]
    for k in (i,i+8):
        ids=d.layouts()[k]
        w=y[:,list(ids)].contiguous()
        start=tick()
        p=m.take(ids).estimate(w)
        seconds=tick()-start
        sha=save(root/f"action{k}.npz",pred=p.cpu().numpy())
        rows.append(dict(action=k,sha=sha,seconds=seconds,measurements=ar.sha(w.cpu().numpy().tobytes())))
    ar.put(root/f"r{i}.json",dict(source=v,records=rows))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    v=lock(home);out=[]
    for i in range(8):
        r=ar.get(root/f"r{i}.json")
        assert r["source"]==v
        out.extend(r["records"])
    assert sorted(q["action"]for q in out)==list(range(d.K))
    for q in out:assert ar.stamp(root/("action%d.npz"%q["action"]))==q["sha"]
    table(root/"timing.csv",out)
    ar.put(root/"sealed.json",dict(decisions=v,records=out))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["timing.csv","sealed.json"],"pack461_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
