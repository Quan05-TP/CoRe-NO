"""H9 Maze from the same pinned pressure test split, excluding H8.

python -B -m transit.external RAW PUBLIC --workers 12

Source https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze
The Well, Polymathic AI, CC BY 4.0. Keep the H8 75-reading mask and frames.
The two storage chunks do not imply two physical parameter regimes.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from candidate.gray import digest, _save, _npz
from evolve import panel
from pathway import external as h8
from pathway.external import TASK, GROUPS, REPO, REV, FIELD, SHAPE, FIRST, FRAME, N, header, sample

LEDGER=Path(h8.__file__).parent/"results"/"ids.csv"


def exclusion():
    with LEDGER.open(encoding="utf8",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["task"]==TASK]
    ids={f"{TASK}-test-{g}-{i:03d}" for g,i in h8.plan()}
    if len(rows)!=N or {r["group"] for r in rows}!=ids:
        raise ValueError("misaligned H8 Maze exclusion ledger")
    pins={r["raw_sha256"] for r in rows}
    if len(pins)!=N:
        raise ValueError("duplicated H8 pressure window")
    return ids,pins


def plan():
    excluded,_=exclusion()
    def key(name):
        return digest(("maze-h9-v1|"+name).encode())
    rounds=[]
    for g in sorted(GROUPS,key=key):
        available=[i for i in range(SHAPE[0]) if f"{TASK}-test-{g}-{i:03d}" not in excluded]
        rounds.append([(g,i) for i in sorted(available,key=lambda i:key(f"{g}-{i:03d}"))])
    result=[pair for row in zip(*rounds) for pair in row][:N]
    if len(result)!=N:
        raise ValueError("exhausted test split")
    return result


def compile_panel(raw,public,workers=8):
    a,b=raw.resolve(),public.resolve()
    if a==b or a in b.parents or b in a.parents or not 1<=workers<=16:
        raise ValueError("separate outputs and 1 to 16 workers required")
    raw.mkdir(exist_ok=True,parents=True)
    public.mkdir(exist_ok=True,parents=True)
    pairs=plan()
    with ThreadPoolExecutor(workers) as pool:
        files=dict(zip(GROUPS,pool.map(header,GROUPS)))
        print(TASK,"headers",len(files),flush=True)
        rows=[]
        for i,row in enumerate(pool.map(sample,pairs),1):
            rows.append(row)
            if i%8==0:
                print(TASK,"windows",i,flush=True)
    fields,targets,pins,starts=zip(*rows)
    ids=[f"{TASK}-test-{g}-{i:03d}" for g,i in pairs]
    x,y=np.stack(fields),np.stack(targets)
    traces=x[:,:,panel.MASK]
    if (len(set(ids))!=N or len(set(pins))!=N or
            len({digest(t.tobytes()) for t in traces})!=N):
        raise ValueError("duplicate indices, native ranges or public traces")
    old_ids,old_pins=exclusion()
    if old_ids.intersection(ids) or old_pins.intersection(pins):
        raise ValueError("reused H8 trajectory or native pressure window")
    blocks={label:g for label,(g,_) in zip(ids,pairs)}
    name=TASK+".test.npz"
    rpin=_npz(raw/name,x=x,y=y,group=np.asarray(ids))
    ppin=_npz(public/name,readings=traces)
    test=dict(count=N,sha256=rpin,ranges=dict(zip(ids,pins)),groups=blocks,
              offsets=dict(zip(ids,starts)),range_length=7*FRAME)
    meta=dict(task=TASK,repo=REPO,revision=REV,test_partition="official test",
              license="CC BY 4.0",files=files,observed_field=FIELD,target_field=FIELD,
              zero_based=True,observed_frames=list(range(FIRST,FIRST+5)),
              target_frames=[FIRST+5,FIRST+6],sites=np.argwhere(panel.MASK).tolist(),
              pooling="zero native center before pooling observations in disjoint cells",
              holdout="H9",excluded_trajectory_count=len(old_ids),
              selection="maze-h9-v1 stratified SHA-256 round robin across two file chunks",
              block_count=len(set(blocks.values())),block_type="file chunk only",
              public_sha256=ppin,splits=dict(test=test),
              checksum_scope="HDF5 metadata prefix and individual 7-frame pressure ranges")
    _save(raw/(TASK+".source.json"),(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
    _save(public/"manifest.json",(json.dumps({name:[rpin,ppin]},indent=2)+"\n").encode())
    print(TASK,N,meta["block_count"],rpin,ppin)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("public",type=Path)
    p.add_argument("--workers",type=int,default=12)
    compile_panel(**vars(p.parse_args()))
