"""Rebuild H10 source arrays and isolated test exports from pinned public byte ranges.

Run: python -Bu -m observatory.replay DEST [--source-only] [--workers 8]
Build all files outside the model's directory. Only source/ enters training.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from . import data

INDEX = Path(__file__).with_name("ranges.json")


def write_index(work, dest):
    """Archive curator utility. Extract public lineage only, excluding local paths."""
    selection = json.loads((dest/"selection.json").read_bytes())
    if data.digest((dest/"selection.json").read_bytes()) != data.SELECTION_SHA256:
        raise ValueError("different selection")
    ledger = json.loads((dest/"private"/"ledger.json").read_bytes())
    source = json.loads((dest/"source"/"manifest.json").read_bytes())
    doc = dict(selection=selection, tasks={}, manifests={})
    for task in data.ALL:
        meta = ledger[task]
        records = dict(test=[[g,meta["raw_sha256"][g]] for g in selection[task]["group"]])
        if task in data.TASKS:
            dev = json.loads((work/"transit_raw"/(task+".source.json")).read_bytes())
            for split in ("train","val"):
                groups = source[f"{task}.{split}.npz"]["group"]
                records[split] = [[g,dev["splits"][split]["ranges"][g]] for g in groups]
        stems = {g.rsplit("-",1)[0] if task!="Maze" else g.rsplit("-",2)[1]
                 for rows in records.values() for g,_ in rows}
        files = {stem:{k:meta["source_files"][stem][k] for k in ("bytes","shape","offset","url")}
                 for stem in stems}
        for record in files.values():
            record["url"] = record["url"].replace("https://hf-mirror.com/","https://huggingface.co/")
            if not record["url"].startswith(("https://huggingface.co/datasets/polymathic-ai/",
                                             "https://darus.uni-stuttgart.de/api/access/datafile/")):
                raise ValueError("non-public dataset")
        doc["tasks"][task] = dict(task=task,files=files,revision=meta["revision"],field=meta["field"],
                                  records=records)
    for key in ("source","queries","labels"):
        doc["manifests"][key] = data.digest((dest/key/"manifest.json").read_bytes())
    validate(doc)
    data.json_save(INDEX,doc)


def validate(doc):
    selection = (json.dumps(doc["selection"],sort_keys=True,indent=2)+"\n").encode()
    if data.digest(selection) != data.SELECTION_SHA256 or set(doc["tasks"])!=set(data.ALL):
        raise ValueError("selection pin")
    seen = set()
    for task,info in doc["tasks"].items():
        splits = info["records"]
        sizes = {"test":64} if task=="Maze" else dict(train=192,val=48,test=64)
        if {k:len(v) for k,v in splits.items()} != sizes or info["task"] != task:
            raise ValueError("split counts")
        if [g for g,_ in splits["test"]] != doc["selection"][task]["group"]:
            raise ValueError("trajectory order")
        for rows in splits.values():
            for group,raw_sha in rows:
                if group in seen or raw_sha in seen or len(raw_sha)!=64:
                    raise ValueError("duplicate or malformed window")
                seen.update((group,raw_sha))
                data.byte_range(info,group)
    return selection


def unpack_split(task,split,rows,values):
    groups,pins = zip(*rows)
    fields,got = zip(*values)
    if got != pins:
        raise ValueError("native range mismatch for "+task+" "+split)
    x,y = data.split_window(np.stack(fields))
    g = np.asarray(groups)
    if split=="test":
        return dict(queries=data.pack(x=x,group=g), labels=data.pack(y=y,group=g))
    return dict(source=data.pack(x=x,y=y,group=g))


def run(dest, workers=8, source_only=False):
    doc = json.loads(INDEX.read_bytes())
    data.save(dest/"selection.json",validate(doc))
    folders = ["source"] if source_only else ["source","queries","labels"]
    manifests = {k:{} for k in folders}
    for split in ("train","val","test"):
        if split=="test" and source_only:
            break
        for task,info in doc["tasks"].items():
            if split not in info["records"]:
                continue
            rows = info["records"][split]
            name = f"{task}.{split}.npz"
            groups = [g for g,_ in rows]
            with ThreadPoolExecutor(workers) as pool:
                values = list(pool.map(lambda g:data.download(info,g,dest/"private"/"cache"),groups))
            for stage,bits in unpack_split(task,split,rows,values).items():
                data.save(dest/stage/name,bits)
                manifests[stage][name] = data.entry(task,groups,bits)
            print(name,len(rows),flush=True)
    for folder,m in manifests.items():
        p = dest/folder/"manifest.json"
        data.json_save(p,m)
        if data.digest(p.read_bytes()) != doc["manifests"][folder]:
            raise ValueError("export mismatch "+folder)
        print(folder,"validated",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=8,choices=range(1,17))
    p.add_argument("--source-only",action="store_true")
    run(**vars(p.parse_args()))
