"""Select unopened active-sensing panels from provider metadata."""
from pathlib import Path
import json
from trial42 import protocol as P,remote as R
from pulse38 import acoustic as A


PANELS=P.TASKS[1:]
SIZES=(72,9,30,29)
GROUPS=(72,1,5,6)
Z=(3,9,15,22)
assert not set(A.Z)&set(Z)


def schedule(meta):
    # Include all files with a leading parameter not used by H42 in that panel.
    previous=R.schedule()
    key=lambda x:x.removesuffix(".h5").split("_")[0]
    tasks={}
    for t,n,g in zip(PANELS,SIZES,GROUPS):
        keys=set()
        available={}
        for p in sorted(meta.glob(t+"_data-*.arrow.json")):
            data=json.loads(p.read_bytes())
            assert keys.isdisjoint(data)
            available.update(data)
            keys.update(data)
        blocked={key(w["id"]) for w in previous[t]}
        keep={i:v for i,v in sorted(available.items())if key(i)not in blocked}
        assert len(keep)==n and len(set(map(key,keep)))==g
        for i,v in keep.items():
            assert v["shard"].startswith(t+"/")
            nt,h,w=v["shape"]
            assert nt>=2173 and h>=60 and w>=60
        tasks[t]=keep
    return dict(revision=P.REVISION,prior=R.DIGEST,tasks=tasks,
                starts=[120,756,1392,2028],clocks=P.CLOCKS,widths=P.WIDTHS,
                wave=dict(template=A.MESH,planes=Z,sources=[1,2,3,4],positions=A.ORIGINS,
                          strides=A.STRIDES,cutoffs=A.CUTS.tolist()))


def write(meta):
    p=Path(__file__).with_name("reserve.json")
    raw=(json.dumps(schedule(meta),sort_keys=True,indent=1)+"\n").encode()
    if p.is_file():assert p.read_bytes()==raw
    else:p.write_bytes(raw)
    print(P.blob(p),len(raw))
