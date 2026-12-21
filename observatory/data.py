"""H10 disjoint queries, indexed by the frozen H9 archive version and time offsets.

Run from repository root: python -Bu -m observatory.data ../work/h10_data
Training files deliberately contain no extra historical interior readings.
"""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import time

import numpy as np

TASKS = ("Acoustic", "RB", "CFD")
ALL = TASKS + ("Maze",)
ARCHIVES = ("chrono_fresh", "chrono_source", "evo_raw", "phase_raw", "phase_second",
            "latent_raw", "latent_fourth", "latent_fifth", "candidate_raw", "subspace_raw",
            "pathway_raw", "transit_raw")
SELECTION_SHA256 = "36d5b1edd082d03b010fa720d66fcab802bba3620a1accbf17878309e87c7a6e"
SOURCE_SHA256 = "fcae41b58adff477be1736e8ffa7e1956098e5e8263bb9c4f380b96e504db72d"


def digest(bits):
    return sha256(bits).hexdigest()


def save(path, bits):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != bits:
            raise ValueError("changed existing data file " + str(path))
        return
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(bits)
    tmp.replace(path)


def json_save(path, data):
    save(path, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def blocks(task, groups):
    return [g.split("Rayleigh_")[-1].rsplit("-", 1)[0] if task == "RB" else g
            for g in groups]


def entry(task, groups, bits):
    return dict(task=task, count=len(groups), group=groups, block=blocks(task, groups),
                sha256=digest(bits))


def source(work, out):
    manifest = {}
    for task in TASKS:
        meta = json.loads((work/"transit_raw"/(task + ".source.json")).read_bytes())
        seen = set()
        for split, n in (("train", 192), ("val", 48)):
            name = f"{task}.{split}.npz"
            bits = (work/"transit_raw"/name).read_bytes()
            if (digest(bits) != meta["splits"][split]["sha256"]
                    or bits != (work/"evo_raw"/name).read_bytes()):
                raise ValueError("changed development data " + name)
            with np.load(BytesIO(bits), allow_pickle=False) as z:
                groups = z["group"].tolist()
                if (len(groups) != n or len(set(groups)) != n or seen.intersection(groups)
                        or set(groups) != set(meta["splits"][split]["ranges"])
                        or z["x"].shape != (n,5,20,20) or z["y"].shape != (n,2,100)
                        or z["x"][:,:,5:15,5:15].any() or not np.isfinite(z["x"]).all()
                        or not np.isfinite(z["y"]).all()):
                    raise ValueError("invalid development data " + name)
            seen.update(groups)
            save(out/"source"/name,bits)
            manifest[name] = entry(task, groups, bits)
    json_save(out/"source"/"manifest.json",manifest)
    if digest((out/"source"/"manifest.json").read_bytes()) != SOURCE_SHA256:
        raise ValueError("source metadata changed")
    print("Source files",len(manifest),flush=True)


def plans(work, ident):
    from transit import panel9, external
    from evolve import data as earlier
    from candidate import fresh
    from pathway import panel8
    from subspace import panel7
    roots = [ident, *(work/name for name in ARCHIVES)]
    for task in TASKS:
        name = task + ".source.json"
        expected, ids, previous = panel9.plan(roots[:-1],task)
        meta = json.loads((roots[-1]/name).read_bytes())
        test = meta["splits"]["test"]
        expected["splits"]["test"] = test
        prior_archive = roots[-1]/(task + ".test.npz")
        if (expected != meta or set(ids) != set(test["ranges"]) or len(ids) != 64
                or digest(prior_archive.read_bytes()) != test["sha256"]):
            raise ValueError("changed H9 data " + task)
        with np.load(prior_archive,allow_pickle=False) as z:
            if z["group"].tolist() != ids:
                raise ValueError("changed H9 order")
        previous.update(test["ranges"].values())
        used = set().union(*(earlier._groups(json.loads((root/name).read_bytes())) for root in roots))
        if len(used) != meta["excluded_trajectory_count"]+64:
            raise ValueError("incorrect exclusion count")
        groups = (panel8.select_rb(meta["files"],used)[0] if task=="RB"
                  else panel7.select(task,meta["files"],used))
        fresh.disjoint_ranges(meta,groups,used)
        yield task, groups, meta, used, previous, roots

    h8_ids,previous = external.exclusion()
    with (Path(external.__file__).parent/"results"/"ids.csv").open(encoding="utf8",newline="") as f:
        h9 = {r["group"]:r["raw_sha256"] for r in csv.DictReader(f) if r["task"]=="Maze"}
    expected = {f"Maze-test-{g}-{i:03d}" for g,i in external.plan()}
    meta = json.loads((work/"transit_extra_raw"/"Maze.source.json").read_bytes())
    if (set(h9) != expected or len(h9)!=64 or set(h9).intersection(h8_ids)
            or h9 != meta["splits"]["test"]["ranges"]):
        raise ValueError("changed Maze ledger")
    previous.update(h9.values())
    used = set(h9) | h8_ids
    def key(g):
        return digest(("maze-h10-v1|"+g).encode())
    remaining = [[f"Maze-test-{g}-{i:03d}" for i in range(external.SHAPE[0])
                  if f"Maze-test-{g}-{i:03d}" not in used] for g in sorted(external.GROUPS,key=key)]
    groups = [g for row in zip(*(sorted(pool,key=key) for pool in remaining)) for g in row][:64]
    yield "Maze",groups,meta,used,previous,[work/"pathway_extra_raw",work/"transit_extra_raw"]


def byte_range(meta,group):
    from evolve import data as earlier
    if meta["task"]!="Maze":
        return earlier._range(meta,group)
    from pathway import external as maze
    g,i = group.rsplit("-",2)[-2:]
    f = meta["files"][g]
    if (g not in maze.GROUPS or not 0<=int(i)<maze.SHAPE[0] or f["url"]!=maze.PREFIX+g+".hdf5"
            or tuple(f["shape"])!=maze.SHAPE or f["offset"]!=maze.OFFSET or f["bytes"]!=maze.SIZE):
        raise ValueError("invalid Maze metadata")
    start = maze.OFFSET+(int(i)*maze.SHAPE[1]+maze.FIRST)*maze.FRAME
    return f["url"],start,7*maze.FRAME,maze.SIZE,maze.SHAPE[2:]


def pack(**arrays):
    b = BytesIO()
    np.savez(b,**arrays)
    return b.getvalue()


def download(meta,group,cache):
    from evolve import data as earlier
    from ident import panels
    from urllib3.exceptions import HTTPError
    import requests
    url,start,size,total,shape = byte_range(meta,group)
    path = cache/(group+".npz")
    pin = path.with_suffix(".sha256")
    if path.exists() and pin.exists() and digest(path.read_bytes()) == pin.read_text():
        with np.load(path,allow_pickle=False) as z:
            full = z["full"]
            if (str(z["group"])==group and int(z["start"])==start and full.shape==(7,20,20)
                    and np.isfinite(full).all()):
                return full,str(z["sha256"])
    for attempt in range(8):
        try:
            host = url if attempt%2==0 else url.replace("huggingface.co/","hf-mirror.com/")
            raw = earlier._request(host,start,size,total)
            break
        except (OSError,ValueError,requests.RequestException,HTTPError) as error:
            print("retry",group,attempt+1,type(error).__name__,flush=True)
            if attempt==7:
                raise RuntimeError("download failed "+group) from None
            time.sleep(min(8,2**attempt))
    frames = np.frombuffer(raw,dtype="<f4").reshape(7,*shape)
    full = panels.coarsen(frames).astype("f4")
    x,y = earlier._project(raw,shape)
    visible = full[:5].copy()
    visible[:,5:15,5:15] = 0
    if not (np.array_equal(x,visible) and np.array_equal(y,full[5:,panels.CORE])):
        raise ValueError("inconsistent projection")
    raw_sha = digest(raw)
    blob = pack(full=full,sha256=raw_sha,start=start,group=group)
    save(path,blob)
    save(pin,digest(blob).encode())
    return full,raw_sha


def compile_data(work,ident,out,workers):
    source(work,out)
    plan = list(plans(work,ident))
    chosen = {}
    for t,groups,meta,used,previous,roots in plan:
        if len(groups)!=64 or len(set(groups))!=64 or set(groups).intersection(used):
            raise ValueError("unsafe sample selection")
        chosen[t] = dict(group=groups,block=blocks(t, groups),excluded=len(used),
                         earlier_ledgers=[digest((r/(t+".source.json")).read_bytes()) for r in roots],
                         observed=meta["observed_frames"],target=meta["target_frames"])
    json_save(out/"selection.json",chosen)
    if digest((out/"selection.json").read_bytes()) != SELECTION_SHA256:
        raise ValueError("H10 selection differs from the pre-download inventory")
    print("Selection",digest((out/"selection.json").read_bytes()),flush=True)
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(download,meta,g,out/"private"/"cache"):g
                for _,groups,meta,_,_,_ in plan for g in groups}
        data,missing = {},[]
        for f in as_completed(jobs):
            try:
                data[jobs[f]] = f.result()
            except RuntimeError:
                missing.append(jobs[f])
                continue
            if len(data)%16==0:
                print(len(data),"of",len(jobs),flush=True)
        if missing:
            raise RuntimeError("missing ranges, rerun to resume "+str(missing))
    export(plan,out,data)


def split_window(fields):
    if fields.shape[1:] != (7,20,20) or not np.isfinite(fields).all():
        raise ValueError("expected finite seven-frame fields")
    x = fields[:,:5].copy()
    x[:,:,5:15,5:15] = 0
    y = fields[:,5:,5:15,5:15].reshape(len(fields),2,100).copy()
    return x,y


def export(plan,out,data):
    from evolve.panel import MASK
    from subspace.panel7 import check_readings
    q_manifest, l_manifest, ledger = {}, {}, {}
    seen = set().union(*(row[4] for row in plan))
    for task,groups,meta,used,previous,roots in plan:
        fields,pins = zip(*(data[g] for g in groups))
        if len(set(pins))!=len(groups) or seen.intersection(pins):
            raise ValueError("duplicate native sensor range "+task)
        seen.update(pins)
        x,y = split_window(np.stack(fields))
        check_readings(roots,task,x[:,:,MASK])
        q = pack(x=x,group=np.asarray(groups))
        l = pack(y=y,group=np.asarray(groups))
        name = task+".test.npz"
        save(out/"queries"/name,q)
        save(out/"labels"/name,l)
        q_manifest[name] = entry(task,groups,q)
        l_manifest[name] = entry(task,groups,l)
        partition = Counter("train" if task=="CFD" else g.split("-",2)[1] for g in groups)
        ledger[task] = dict(revision=meta["revision"],field=meta["observed_field"],
                            partition=dict(partition),excluded=len(used),raw_sha256=dict(zip(groups,pins)),
                            query_sha256=digest(q),label_sha256=digest(l),
                            observed_frames=meta["observed_frames"],target_frames=meta["target_frames"],
                            block_count=len(set(blocks(task,groups))),
                            source_files=meta["files"])
        print(task,"partition",dict(partition),"excluded",len(used),
              "blocks",ledger[task]["block_count"],flush=True)
    json_save(out/"queries"/"manifest.json",q_manifest)
    json_save(out/"labels"/"manifest.json",l_manifest)
    json_save(out/"private"/"ledger.json",ledger)
    for stage in ("source","queries","labels"):
        print(stage,digest((out/stage/"manifest.json").read_bytes()),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--work",type=Path,default=Path("../work"))
    p.add_argument("--ident",type=Path,default=Path("../outputs/ident/external"))
    p.add_argument("--workers",type=int,default=12,choices=range(1,17))
    p.add_argument("--source-only",action="store_true")
    args = p.parse_args()
    if args.source_only:
        source(args.work,args.out)
    else:
        compile_data(args.work,args.ident,args.out,args.workers)


if __name__=="__main__":
    main()
