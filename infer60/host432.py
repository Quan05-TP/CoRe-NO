"""Score on CPU cores of the same supercomputer to avoid sharing any timed GPU."""
from pathlib import Path
import sys,torch,numpy as np,time
from .judge432 import manifest,ar,d,p,f,evaluate,save,ROOT
tick=time.monotonic

def run(root,home,i):
    start=tick()
    lock,src=manifest(home)
    a=ar.get(root/"source.json")
    assert a["predictions"]==lock
    path=root/a["target"]["file"]
    assert ar.stamp(path)==a["target"]["sha"]
    y=d.target(torch.from_numpy(np.load(path,allow_pickle=False)))
    torch.set_num_threads(1)
    data=[];rows=[];refs=[]
    for q in src["records"]:
        if q["slot"]!=i:continue
        name=f.label(q["method"],q["seed"],q["budget"])+"_"+q["layout"]
        p0=home/p.ROOT/(name+".npz")
        assert ar.stamp(p0)==q["sha"]
        with np.load(p0,allow_pickle=False)as z:
            pred,risk=[torch.from_numpy(z[k])for k in ("prediction","risk")]
        loss,select=evaluate(y,pred,risk)
        refs.append({k:q[k]for k in ("method","seed","layout","budget")})
        rows.extend({**refs[-1],**item}for item in select)
        data.append(loss)
        print("score",name,round(loss[:,2].mean(),6),round(tick()-start,2),flush=True)
    assert len(data)==18
    sha=save(root/f"out{i}.npz",loss=np.stack(data))
    ar.put(root/f"r{i}.json",dict(sha=sha,diagnostics=rows,refs=refs))
    print("end",i,round(tick()-start,2),flush=True)
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
    assert root.name==ROOT
    run(root,home,job)
