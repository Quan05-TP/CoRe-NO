"""Download only the selected time ranges. Keep target bodies out of model inputs."""
import json,time
import numpy as np
from . import remote as R,protocol as P
from pulse38.temperature import reduce_cells
from inverse29 import sampling as S


def key(task,j):
    return f"Real{P.TASKS.index(task)}_{j:03}"


def inputs(task,j,spec,shape):
    t,h,w=shape
    assert t>=max(spec["starts"])+25
    assert min(h,w)>=60
    for first in spec["starts"]:
        for d in P.CLOCKS:
            for width,i,k in P.views(h,w):
                name=f"{key(task,j)}_{first}_{d}_{width}_{i}_{k}"
                yield name,first,d,width,i,k


def single(dest,job):
    task,j,spec,meta=job
    code=key(task,j)
    if S.saved(dest,code):return code
    t,h,w=meta["shape"]
    base=meta["byte"]
    frame=h*w*4
    bounds=[]
    data={}
    for position in spec["starts"]:
        start=base+position*frame
        end=start+25*frame
        assert base<=start<end<=base+t*frame
        buf,size=R.acquire(P.URL+meta["shard"],start,end)
        assert size==meta["length"]
        part=np.frombuffer(buf,dtype="<f4").reshape(25,h,w)
        assert np.isfinite(part).all(),(code,position,"nonfinite")
        data[position]=part
        bounds.append(dict(start=int(start),stop=int(end),digest=R.sha256(buf).hexdigest()))
    arrays=[]
    names=[]
    times=[]
    for name,first,gap,d,i,k in inputs(task,j,spec,meta["shape"]):
        a=np.arange(7)*gap
        view=data[first][a,i:i+d,k:k+d].astype(np.float64)
        arrays.append(reduce_cells(view,d))
        names.append(name)
        times.append(first+a)
    assert len(arrays)==180 and len(set(names))==180
    facts=dict(task=task,location=meta,bounds=bounds,**spec)
    S.deposit(dest,code,np.stack(arrays),names,np.stack(times),**facts)
    return code


def jobs(root,subset=P.TASKS):
    schedule=R.schedule()
    for task in subset:
        meta=json.loads((root/"meta"/(task+".json")).read_bytes())
        for j,spec in enumerate(schedule[task]):
            yield task,j,spec,meta[spec["id"]]


def study(root,subset=P.TASKS,workers=3):
    dest=root/"held"
    records=list(jobs(root,subset))
    total=len(records)
    start=time.monotonic()
    faults=[]
    with R.cf.ThreadPoolExecutor(workers)as pool:
        pending={pool.submit(single,dest,job):job[:2]for job in records}
        for n,q in enumerate(R.cf.as_completed(pending),1):
            try:
                print("measured",q.result(),n,total,round(time.monotonic()-start,1),flush=True)
            except Exception as e:
                print("failure",pending[q],type(e).__name__,flush=True)
                faults.append((pending[q],type(e).__name__))
    if faults:raise RuntimeError(faults)


def inspect(root,output=None):
    specs=[]
    used=set()
    for task,j,spec,meta in jobs(root):
        name=key(task,j)
        assert S.saved(root/"held",name)
        path=root/"held"/"index"/(name+".json")
        doc=json.loads(path.read_bytes())
        fact=doc["facts"]
        assert doc["key"]==name and doc["n"]==len(set(doc["ids"]))==180
        assert fact["task"]==task and fact["location"]==meta
        assert all(fact[k]==v for k,v in spec.items())
        expected=list(inputs(task,j,spec,meta["shape"]))
        assert doc["ids"]==[t[0] for t in expected]
        assert doc["times"]==[(first+d*np.arange(7)).tolist()for _,first,d,*_ in expected]
        assert len(fact["bounds"])==4 and len(set(spec["starts"]))==4
        t,h,w=meta["shape"]
        for a,first in zip(fact["bounds"],spec["starts"]):
            assert a["start"]==meta["byte"]+4*h*w*first
            assert a["stop"]==a["start"]+4*h*w*25
            assert R.re.fullmatch("[a-f0-9]{64}",a["digest"])
            assert a["digest"]not in used
            used.add(a["digest"])
        specs.append(dict(key=name,n=doc["n"],digest=P.blob(path),
                          observed=doc["observed"],sealed=doc["sealed"],**fact))
    assert len(specs)==102 and len(used)==408 and sum(v["n"]for v in specs)==P.N
    if output:
        raw=(json.dumps(specs,sort_keys=True,indent=1)+"\n").encode()
        if output.exists():assert output.read_bytes()==raw
        else:output.write_bytes(raw)
        print("manifest",R.sha256(raw).hexdigest(),"bytes",sum(
            a["stop"]-a["start"] for r in specs for a in r["bounds"]),flush=True)
    return specs
