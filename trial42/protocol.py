"""Only public metadata is needed to lock the sample."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np


REVISION="171ca0ef05e3ea13047f0c6d1fe31ec8fb561a38"
PROJECT="AI4Science-WestlakeU/RealPDEBench"
URL=f"https://huggingface.co/datasets/{PROJECT}/resolve/{REVISION}/"
FILES=("hf_dataset/test_index_real.json","hf_dataset/real/dataset_info.json",
       "out_dist_test_params_real.json","in_dist_test_params_real.json","channels.json")
TASKS=("combustion","cylinder","controlled_cylinder","fsi","foil")
SIZES=(30,20,20,12,20)
CLOCKS=(1,2,4)
WIDTHS=(20,40,60)
ORDER=428912
N=18360


def blob(f):
    return sha256(f.read_bytes()).hexdigest()


def meta(src,t,k):
    return src/(t+"_"+k.split("/")[-1])


def items(folder,t):
    names={}
    for k in FILES:
        path=meta(folder,t,k)
        names[k]=json.loads(path.read_bytes())
    def read(i):
        return names[FILES[i]]
    index=read(0)
    shape=read(1)
    columns=tuple(shape["features"])
    field="observed"if t=="combustion"else "v"
    assert columns[:2 if t=="combustion"else 3]==(
        ("sim_id","observed")if t=="combustion"else ("sim_id","u","v"))
    assert shape["features"][field]["dtype"]=="binary"
    ids=sorted({r["sim_id"]for r in index})
    assert not set(read(2))&set(read(3))
    groups={name:"out"for name in read(2)}
    groups.update({name:"in"for name in read(3)})
    if t=="combustion":
        assert not groups
        groups={name:"test"for name in ids}
    assert len(groups)==SIZES[TASKS.index(t)]
    limit=dict(combustion=2001,fsi=2173).get(t,3990)
    rows=[]
    for name,part in sorted(groups.items()):
        assert name in ids
        valid=sorted(set(r["time_id"]for r in index if r["sim_id"]==name
                         and 0<=r["time_id"]<=limit-25))
        picks=[valid[k*(len(valid)-1)//3]for k in range(4)]
        if min(np.diff(picks))<25:
            picks=[]
            for u in valid:
                if not picks or u>=picks[-1]+25:picks.append(u)
            picks=picks[:4]
        assert len(set(picks))==4 and min(np.diff(picks))>=25
        rows.append(dict(id=name,group=part,column=field,starts=picks))
    return rows


def views(height,width):
    for d in WIDTHS:
        assert d<=min(height,width)
        i=(height-d)//2
        j=(width-d)//2
        loc=((i,j),(i,0),(i,width-d),(0,j),(height-d,j))
        assert len(set(loc))==5
        for h,w in loc:yield int(d),int(h),int(w)


def header(src):
    tasks={i:items(src,i)for i in TASKS}
    schedule={k:{f:blob(meta(src,k,f))for f in FILES}for k in TASKS}
    assert sum(map(len,tasks.values()))*4*len(WIDTHS)*5*len(CLOCKS)==N
    return dict(revision=REVISION,project=PROJECT,tasks=tasks,starts=4,widths=WIDTHS,
                intervals=CLOCKS,total=N,metadata=schedule)


def plan(src,dest):
    raw=(json.dumps(header(src),sort_keys=True,indent=1)+"\n").encode()
    if dest.exists():assert dest.read_bytes()==raw
    else:dest.write_bytes(raw)
    print(dest.name,len(raw),sha256(raw).hexdigest())
