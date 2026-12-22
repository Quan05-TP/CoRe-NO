"""H11 pre-download selection lock, external queries and isolated score arrays."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from observatory import data as h10
from observatory.replay import INDEX, run as replay_source
from evolve import data as legacy
from candidate.fresh import _pins, disjoint_ranges
from pathway import external as maze

H10_INDEX = "27f9771663398a42c7308179d7ba5159b8d0f6655ff264c55879653d091bfd83"
MAZE_HEADER = "677ca95dd158bef912895519241d298d6575d8aaaaa993b49974d0f53262c064"
INVENTORY = "c446db8c8e16f5f79792b250d90396840ee18a8e61e15c53d6cf23d44ebef1df"
SELECTION = "e56a32ae3d6b6fb0a032d054ddb9d6872d4f3fadc651557c948bd22bf386c022"
QUERIES = "d16c41713451a0655729f1263ffc49ac7588fe7eb65a986ada79f9b1403d4d8a"
LABELS = "53cead8635a6a21fe5ce57fd3cb14d1afb0cb391a642fdac94205b374f2570f0"
LINEAGE = "834a4daea14619a43a42eb19ef4171030c4323f705f033e7fbcc6cda1adf71ac"
COUNTS = {"Acoustic":64, "RB":14, "CFD":64, "Maze":64}
AVAILABLE = {"Acoustic":144, "RB":14, "CFD":7840, "Maze":208}
EXCLUDED = {"Acoustic":1456, "RB":1464, "CFD":2160, "Maze":192}
PARTITIONS = {"Acoustic":{"train":64}, "RB":{"train":14}, "CFD":{"train":64},
              "Maze":{"test":8,"valid":56}}


def index():
    raw = INDEX.read_bytes()
    if h10.digest(raw.replace(b"\r\n",b"\n")) != H10_INDEX:
        raise ValueError("H10 range inventory changed")
    return json.loads(raw)


def order(name):
    return h10.digest(("h11-v1|"+name).encode())


def origin(task, group):
    return "train" if task=="CFD" else group.split("-",2)[1]


def published():
    raw = Path(__file__).with_name("inventory.json").read_bytes()
    if h10.digest(raw.replace(b"\r\n",b"\n"))!=INVENTORY:
        raise ValueError("changed H11 archive inventory")
    return json.loads(raw)


def expand(task,archive_item,idx):
    """Recover prior IDs and offsets without local archives or any target arrays."""
    old = set()
    width = 5 if task=="CFD" else 3
    for stem,ranges in archive_item["used"].items():
        for r in ranges.split(","):
            ends = list(map(int,r.split("-")))
            lo,hi = ends[0],ends[-1]
            if not 1<=len(ends)<=2 or not 0<=lo<=hi:
                raise ValueError("bad interval")
            for i in range(lo,hi+1):
                group = f"{stem}-{i:0{width}d}"
                if group in old:
                    raise ValueError("duplicate old ID")
                old.add(group)
    m = idx["tasks"][task]
    meta = dict(m,files={**m["files"],**archive_item["extra"]})
    ref = idx["selection"][task]
    pins = set()
    for rows in m["records"].values():
        for g,pin in rows:
            if g not in old:
                raise ValueError("absent H10 ID")
            pins.add(pin)
    if len(old)!=EXCLUDED[task] or set(m["files"]) & set(archive_item["extra"]):
        raise ValueError("changed history")
    meta.update(observed_frames=ref["observed"],target_frames=ref["target"])
    return old,pins,meta


def archive(work, ident, task, idx):
    if task=="Maze":
        paths = [work/"pathway_extra_raw",work/"transit_extra_raw"]
    else:
        paths = [ident,*(work/f for f in h10.ARCHIVES)]
    # Metadata only. Never read a historical test target file or score table.
    docs = [(p/(task+".source.json")).read_bytes() for p in paths]
    ref = idx["selection"][task]
    if [h10.digest(b) for b in docs] != ref["earlier_ledgers"]:
        raise ValueError("changed historical metadata "+task)
    old,hashes = set(),set()
    for doc in map(json.loads,docs):
        old.update(legacy._groups(doc))
        for part in doc["splits"].values():
            hashes.update(_pins(part.get("ranges",part.get("ranges_sha256",{}))))
    if len(old)!=ref["excluded"] or old.intersection(ref["group"]):
        raise ValueError("changed H10 exclusion "+task)
    latest = idx["tasks"][task]["records"]["test"]
    if [g for g,_ in latest]!=ref["group"]:
        raise ValueError("inconsistent H10 order")
    old.update(g for g,_ in latest)
    hashes.update(pin for _,pin in latest)
    if len(old)!=EXCLUDED[task]:
        raise ValueError("history count "+task)
    meta = json.loads(docs[-1])
    return old,hashes,meta


def inventory(task,meta,old):
    avail = defaultdict(list)
    if task=="Maze":
        for chunk in range(16,20):
            partition = "valid" if chunk<18 else "test"
            for i in range(maze.SHAPE[0]):
                g = f"Maze-{partition}-chunk_{chunk}-{i:03d}"
                if g not in old:
                    avail[(partition,f"chunk_{chunk}")].append(g)
    else:
        for stem,f in meta["files"].items():
            stratum = stem.split("Rayleigh_")[-1] if task=="RB" else task
            if task=="RB" and stratum in legacy.PILOT+legacy.EARLY_TEST:
                continue
            for i in range(f["shape"][0]):
                g = (f"CFD-{i:05d}" if task=="CFD" else f"{stem}-{i:03d}")
                if g not in old:
                    avail[(origin(task,g),stratum)].append(g)
    if sum(map(len,avail.values())) != AVAILABLE[task]:
        raise ValueError("changed eligible inventory "+task)
    result = []
    for split in ("test","valid","train"):
        groups = [sorted(avail[s],key=order) for s in sorted(avail,key=lambda k:order(k[1]))
                  if s[0]==split]
        for j in range(max(map(len,groups),default=0)):
            result.extend(pool[j] for pool in groups if len(pool)>j)
    selected = result[:COUNTS[task]]
    if (len(set(selected))!=COUNTS[task] or old.intersection(selected) or
            Counter(origin(task,g) for g in selected)!=PARTITIONS[task]):
        raise ValueError("invalid H11 split "+task)
    if task=="Maze":
        intervals = sorted(maze_range(g)[:3] for g in [*old,*selected])
        for (a,start,size),(b,next_start,_) in zip(intervals,intervals[1:]):
            if a==b and start+size>next_start:
                raise ValueError("overlapping Maze byte intervals")
    else:
        if any(g.rsplit("-",1)[0] not in meta["files"] for g in old):
            raise ValueError("missing historical file")
        disjoint_ranges(meta,selected,old)
    return selected


def copy_development(src,root):
    bits = (src/"manifest.json").read_bytes()
    if h10.digest(bits)!=h10.SOURCE_SHA256:
        raise ValueError("changed H10 development manifest")
    for filename,entry in json.loads(bits).items():
        content = (src/filename).read_bytes()
        if h10.digest(content)!=entry["sha256"]:
            raise ValueError("changed development archive "+filename)
        h10.save(root/"source"/filename,content)
    h10.save(root/"source"/"manifest.json",bits)


def plan(work=None,ident=None):
    idx,prior = index(),published()
    docs,all_previous,selected = {},set(),{}
    for t in h10.ALL:
        old,hashes,meta = expand(t,prior[t],idx)
        if work is not None:
            local_ids,local_pins,local_meta = archive(work,ident,t,idx)
            if old!=local_ids or not hashes.issubset(local_pins):
                raise ValueError("published exclusions disagree with archive")
            hashes,meta = local_pins,local_meta
        groups = inventory(t,meta,old)
        selected[t] = dict(group=groups,block=h10.blocks(t,groups),
                           partition=[origin(t,g) for g in groups],
                           excluded=len(old),eligible=AVAILABLE[t],
                           exclusions_sha256=h10.digest(("\n".join(sorted(old))+"\n").encode()),
                           earlier_ledgers=idx["selection"][t]["earlier_ledgers"]+[H10_INDEX],
                           observed=meta["observed_frames"],target=meta["target_frames"])
        all_previous.update(hashes)
        docs[t] = meta
    if work is not None and len(all_previous)!=8144:
        raise ValueError("incomplete historical range audit")
    if json_digest(selected)!=SELECTION:
        raise ValueError("selection changed")
    return selected,docs,all_previous


def json_digest(value):
    return h10.digest((json.dumps(value,sort_keys=True,indent=2)+"\n").encode())


def maze_range(g):
    task,part,chunk,member = g.split("-")
    if (task!="Maze" or part not in ("test","valid") or chunk not in
            {"test":["chunk_18","chunk_19"],"valid":["chunk_16","chunk_17"]}[part] or
            not 0<=int(member)<maze.SHAPE[0] or f"{int(member):03d}"!=member):
        raise ValueError("unexpected maze id")
    url = maze.PREFIX.replace("/test/",f"/{part}/")+chunk+".hdf5"
    start = maze.OFFSET+(int(member)*maze.SHAPE[1]+maze.FIRST)*maze.FRAME
    return url,start,7*maze.FRAME,maze.SIZE,maze.SHAPE[-2:]


def get(url, start, size, total):
    for attempt in range(8):
        try:
            host = url if attempt%2==0 else url.replace("huggingface.co/","hf-mirror.com/")
            return legacy._request(host,start,size,total)
        except (OSError,ValueError,maze.requests.RequestException,maze.HTTPError) as error:
            print("retry",start,attempt+1,type(error).__name__,flush=True)
            if attempt==7:
                raise RuntimeError(f"download failed at {url} byte {start}") from None
            time.sleep(min(8,2**attempt))


def check_header(url):
    header = get(url,0,65536,maze.SIZE)
    if h10.digest(header)!=MAZE_HEADER:
        raise ValueError("changed Maze header")
    with maze.h5py.File(maze._Header(header,maze.SIZE),"r") as h:
        field = h[maze.FIELD]
        if (field.shape!=maze.SHAPE or field.dtype.str!="<f4" or
                field.chunks or field.compression or field.id.get_offset()!=maze.OFFSET):
            raise ValueError("unexpected pressure layout")


def clip(task,meta,g):
    url,start,size,total,shape = maze_range(g) if task=="Maze" else legacy._range(meta,g)
    raw = get(url,start,size,total)
    x,y = legacy._project(raw,shape)
    record = dict(group=g,partition=origin(task,g),url=url,start=start,size=size,
                  bytes=total,sha256=h10.digest(raw))
    return x,y,record


def fetch(selection,docs,seen,out,workers):
    if json_digest(selection)!=SELECTION or h10.digest((out/"selection.json").read_bytes())!=SELECTION:
        raise ValueError("H11 selection changed")
    if any((out/k/(t+".test.npz")).exists() for k in ("queries","labels") for t in h10.ALL):
        raise ValueError("use a clean export directory")
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(check_header,sorted({maze_range(g)[0] for g in selection["Maze"]["group"]})))
        print("Maze headers match",flush=True)
        jobs = {pool.submit(clip,t,docs[t],g):g for t,item in selection.items()
                for g in item["group"]}
        for job in as_completed(jobs):
            x,y,record = job.result()
            if record["sha256"] in seen:
                raise ValueError("duplicate raw clip "+jobs[job])
            seen.add(record["sha256"])
            rows[jobs[job]] = (x,y,record)
            if len(rows)%10==0 or len(rows)==len(jobs):
                print(len(rows),"/",len(jobs),flush=True)
    manifests = {"queries":{}, "labels":{}}
    pending = {}
    lineage = dict(selection_sha256=SELECTION,source_sha256=h10.SOURCE_SHA256,
                   maze_header=MAZE_HEADER,records={})
    for t,item in selection.items():
        groups = item["group"]
        xx,yy,records = zip(*(rows[g] for g in groups))
        x,y = np.stack(xx),np.stack(yy)
        if (x.shape!=(COUNTS[t],5,20,20) or y.shape!=(COUNTS[t],2,100) or
                len({h10.digest(a.tobytes()) for a in xx})!=COUNTS[t]):
            raise ValueError("bad shape or duplicate query "+t)
        name = t+".test.npz"
        lineage["records"][t] = records
        for stage,key,values in (("queries","x",x),("labels","y",y)):
            bits = h10.pack(**{key:values},group=np.asarray(groups))
            pending[out/stage/name] = bits
            manifests[stage][name] = h10.entry(t,groups,bits)
    for stage,m in manifests.items():
        lineage[stage+"_sha256"] = json_digest(m)
    if (lineage["queries_sha256"]!=QUERIES or lineage["labels_sha256"]!=LABELS or
            json_digest(lineage)!=LINEAGE):
        raise ValueError("range or projected archive hash changed")
    for file,bits in pending.items():
        h10.save(file,bits)
    for stage,m in manifests.items():
        h10.json_save(out/stage/"manifest.json",m)
        print(stage,lineage[stage+"_sha256"],flush=True)
    h10.json_save(out/"lineage.json",lineage)
    print("lineage",h10.digest((out/"lineage.json").read_bytes()),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--work",type=Path,help="curator only, audit the original metadata archives")
    parser.add_argument("--source",type=Path,help="reuse a pinned H10 source/ folder")
    parser.add_argument("--ident",type=Path,default=Path("../outputs/ident/external"))
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--plan-only",action="store_true")
    args = parser.parse_args()
    selection,docs,seen = plan(args.work,args.ident)
    h10.json_save(args.out/"selection.json",selection)
    print("H11 selection",SELECTION,flush=True)
    if args.plan_only:
        return
    if args.source:
        copy_development(args.source,args.out)
    elif args.work:
        copy_development(args.work/"h10_data"/"source",args.out)
    else:
        with TemporaryDirectory() as folder:
            replay_source(Path(folder),workers=args.workers,source_only=True)
            copy_development(Path(folder)/"source",args.out)
    fetch(selection,docs,seen,args.out,args.workers)


if __name__=="__main__":
    main()
