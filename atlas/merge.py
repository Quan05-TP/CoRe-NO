"""Ingest stopped, pre-freeze Atlas shards into a locked formal coordinator.

Call import_shards on every non-smoke launch, after run.preflight and the
coordinator lock, but before creating a worker pool. Never import optimizer
states, active progress, scores or freeze files. Unmatched partial panels
stay in unscored/ and are refitted by the coordinator. The immutable ledger
also guards interrupted copies: an incomplete import cannot resume training.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

from .run import HERE, MATRIX, digest

ATLAS = "train episodes qpe baseline_experts baseline_operators baselines twins".split()
LEGACY = ("baselines episodes other_data fetch_air followup/__init__ followup/panel "
          "followup/observable followup/spatial intervention/__init__ "
          "intervention/fixed intervention/air").split()
REQUIRED = {"atlas/"+s+".py" for s in ATLAS} | {"zero423/"+s+".py" for s in LEGACY}
SHA = re.compile(r"[a-f0-9]{64}")
PUBLIC = {"HX","LDC","AR","CY","EL","PO"}


def _check(ok, detail):
    if not ok:
        raise ValueError("shard import: "+str(detail))


def _path(base, rel, *, directory=False, create=False):
    """Only manifest-derived components are accepted. Never follow child links."""
    p = base
    parts = rel.split("/")
    for i, name in enumerate(parts):
        _check(name not in ("", ".", "..") and re.fullmatch(r"[A-Za-z0-9._-]+",name), rel)
        p = p/name
        is_dir = directory or i<len(parts)-1
        if create and is_dir:
            p.mkdir(exist_ok=True)
        if not os.path.lexists(p):
            _check(not is_dir and create, "missing "+str(p))
            continue
        meta = p.lstat()
        _check(not (getattr(meta,"st_file_attributes",0) & 0x400) and
               (stat.S_ISDIR(meta.st_mode) if is_dir else stat.S_ISREG(meta.st_mode)),
               "refusing link or wrong file type "+str(p))
    return p


def _json(path):
    _check(path.stat().st_size<=32<<20, "unexpected receipt size")
    obj = json.loads(path.read_text(encoding="utf8"))
    _check(isinstance(obj,dict), "invalid JSON object "+str(path))
    return obj


def _environment(gpu):
    import torch
    return dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,
                python=platform.python_version())


def _local_code():
    # Full checkouts can contain more zero423 scripts than work/cloud_pack.py.
    files = [HERE/(s+".py") for s in ATLAS] + list((HERE.parent/"zero423").rglob("*.py"))
    return {p.relative_to(HERE.parent).as_posix():
            hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in files}


def _schema(path):
    # Compare tensor storage sizes and pickle *bytes*, never unpickle shard
    # files. Torch state_dict metadata is invariant across steps within a fit.
    with zipfile.ZipFile(path) as archive:
        names = {}
        for item in archive.infolist():
            _, slash, key = item.filename.partition("/")
            _check(slash and key not in names and item.compress_type==zipfile.ZIP_STORED,
                   "invalid checkpoint structure")
            names[key] = item.file_size
        _check("data.pkl" in names and names["data.pkl"]<32<<20 and "data/0" in names,
               "missing tensor metadata")
        _check(archive.testzip() is None, "checkpoint CRC failed")
        header = next(x for x in archive.namelist() if x.endswith("/data.pkl"))
        return hashlib.sha256(archive.read(header)).hexdigest(), {
            k:v for k,v in names.items() if k.startswith("data/")}


def _row(rec, row, records):
    key = row["id"]
    _check(rec.get("key")==key and rec.get("smoke") is False, "wrong row/diagnostic "+key)
    _check(SHA.fullmatch(str(rec.get("sha256"))), "weight digest "+key)
    for k in ("steps","best_step","params","checks"):
        _check(type(rec.get(k)) is int and rec[k]>=0, k+" "+key)
    _check(rec["best_step"]<=rec["steps"] and 1<=rec["checks"]<=10, "counters "+key)
    _check((rec["steps"]>0 and rec["params"]>0) or
           (rec["steps"]==rec["params"]==0 and row["model"] in ("ClimateRidge","CoarseDA")),
           "missing training "+key)
    for k in ("seconds","val"):
        _check(type(rec.get(k)) in (float,int) and math.isfinite(rec[k]) and rec[k]>=0, k+" "+key)
    _check(rec["seconds"]>0,"empty duration "+key)
    deps = list(filter(None,row["depends_on"].split("|")))
    _check(set(deps)<=records.keys(),"missing local dependency "+key)
    expected = (min((records[k]["val"],records[k]["config"]) for k in deps)[1]
                if deps else row["config"])
    _check(rec.get("config")==expected and expected in ("A","B","C"),"wrong config "+key)


def _scan(source, rows, pins, matrix, code, local):
    stamp = _json(_path(source,"shard.json"))
    _check(stamp.get("matrix")==matrix, "changed matrix")
    _check(isinstance(stamp.get("code"),dict),"missing code hashes")
    shipped = {k.replace(chr(92),"/"):v for k,v in stamp["code"].items()}
    _check(len(shipped)==len(stamp["code"]) and REQUIRED<=shipped.keys()
           and all(k in code and code[k]==v for k,v in shipped.items()),"changed or missing code")
    env = {k:stamp.get(k) for k in local}
    _check(all(isinstance(v,str) and v.strip() for v in env.values()),"missing runtime stamp")
    if os.path.lexists(source/"lanes.json"):
        config = _json(_path(source,"lanes.json"))
        _check(all(config.get(k)==v for k,v in stamp.items()) and
               type(config.get("lanes")) is int and config["lanes"] >= 1 and
               config.get("threads")==1 and SHA.fullmatch(str(config.get("scheduler"))),
               "invalid concurrency stamp")
        env.update(lanes=config["lanes"],threads=1,scheduler=config["scheduler"])
    tasks = stamp.get("tasks")
    _check(isinstance(tasks,list) and len(tasks)==len(set(tasks)) and set(tasks)<=pins.keys(),
           "invalid task ownership")
    permitted = {k:r for k,r in rows.items() if r["task"] in tasks
                 and r["track"] in ("single","ablate","exposure")}
    present = {p.stem for p in _path(source,"done",directory=True).glob("*.json")}
    _check(present<=permitted.keys(),"foreign receipt in done/")
    used = {permitted[k]["task"] for k in present}
    for t in used:
        _check(_path(source,t+".pin").read_text().strip()==pins[t] and SHA.fullmatch(pins[t]),
               "changed data "+t)
    records, items = {}, {}
    for key,row in permitted.items():  # authoritative topological order
        if key not in present:
            continue
        receipt = _path(source,"done/"+key+".json")
        rec = _json(receipt)
        _row(rec,row,records)
        records[key] = rec
        weight = _path(source,"weights/"+key+".pt")
        _check(digest(weight)==rec["sha256"],"changed weights "+key)
        item = dict(receipt=digest(receipt),weight=rec["sha256"],state={},
                    reason="",task=row["task"],track=row["track"])
        items[key] = item
        if row["track"]=="exposure":
            steps = rec["steps"]
            if steps<500 or steps>5000:
                item["reason"] = "no valid fixed-step milestone"
                continue
            schema = _schema(weight)
            for step in range(500,steps+1,500):
                rel = f"state/{key}.{step}.pt"
                if not os.path.lexists(source/rel):
                    item["reason"] = "missing exposure milestone"
                    continue
                p = _path(source,rel)
                try:
                    if _schema(p)!=schema:
                        item["reason"] = "incompatible exposure milestone"
                        continue
                except (ValueError,zipfile.BadZipFile,EOFError):
                    item["reason"] = "damaged exposure milestone"
                    continue
                # The old trainer did not sign intermediate snapshots.
                # Pin content now and verify it again on every resume.
                item["state"][str(step)] = digest(p)

    for task in sorted(used):
        primary = {k for k,r in permitted.items() if r["task"]==task and r["track"]!="exposure"}
        exposure = {k for k,r in permitted.items() if r["task"]==task and r["track"]=="exposure"}
        if env!=local and not primary<=present:
            for k in primary & present:
                items[k]["reason"] = "partial single/ablate block on different hardware or runtime"
        # All exposure seeds and methods on a system must share a runtime,
        # and each seed's common comparison checkpoint must really exist.
        if not exposure<=present or any(items[k]["reason"] for k in exposure):
            for k in exposure & present:
                items[k]["reason"] = items[k]["reason"] or "incomplete exposure block"
    return dict(stamp=digest(source/"shard.json"),runtime=env,
                pins={t:pins[t] for t in sorted(used)},rows=items)


def _publish(path, writer, expected):
    if path.exists():
        _check(digest(path)==expected,"existing artifact conflict "+str(path))
        return
    fd,tmp = tempfile.mkstemp(prefix=".import-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        _check(digest(tmp)==expected,"source changed during import")
        # Hard-link publish is atomic and never clobbers an existing name.
        os.link(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _files(key,item):
    for step,h in item["state"].items():
        _check(step in {str(n) for n in range(500,5001,500)},"invalid exposure ledger")
        yield f"state/{key}.{step}.pt",h
    yield "weights/"+key+".pt",item["weight"]
    yield "done/"+key+".json",item["receipt"]


def import_shards(paths, out, rows, inputs, gpu):
    """Validate complete rows, import only fair blocks, return imports.json content.

    Existing imports are immutable. Supply the exact same sources to repair
    an interrupted copy. A subsequent ordinary resume needs no source mounts.
    The caller holds the coordinator's exclusive lock throughout this call.
    """
    out = Path(out).resolve(strict=True)
    paths = list(paths or [])
    if not paths and not os.path.lexists(out/"imports.json"):
        return None
    matrix = digest(MATRIX)
    local = _environment(gpu)
    owned = {r["id"]:r for r in rows}
    _check(len(owned)==len(rows) and all(
        re.fullmatch(r"[A-Za-z0-9_.-]+",k) and
        k==".".join(str(r[c]) for c in ("stage","track","task","model","seed","config"))
        for k,r in owned.items()), "invalid row index")
    lock = _json(_path(out,"lock.json"))
    _check(not lock.get("smoke",True) and lock.get("manifest")==matrix and
           lock.get("inputs")==inputs and lock.get("ids")==list(owned), "wrong coordinator lock")
    ledger = _path(out,"imports.json",create=True)
    previous = _json(ledger) if ledger.exists() else None
    header = dict(version=1,local=local,matrix=matrix,inputs=inputs)
    if previous:
        _check(all(previous.get(k)==v for k,v in header.items()),"changed coordinator runtime or inputs")
    with ExitStack() as stack:
        sources, scans = {}, {}
        seen = set()
        code = _local_code()
        for supplied in paths:
            source = Path(supplied).resolve(strict=True)
            _check(out!=source and out not in source.parents and source not in out.parents,
                   "source and destination overlap")
            if os.path.lexists(source/"coordinator.lock"):
                guard = stack.enter_context(_path(source,"coordinator.lock").open("rb"))
                if os.name=="posix":
                    import fcntl
                    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            scan = _scan(source,owned,inputs,matrix,code,local)
            _check(not (seen & scan["rows"].keys()),"duplicate row owners")
            seen.update(scan["rows"])
            key = scan["stamp"]
            _check(key not in scans,"duplicate shard stamp")
            sources[key], scans[key] = source,scan
        if paths:
            # Joint models are always fitted locally. A different single-task
            # machine/runtime prevents a same-compute joint vs single claim.
            runtimes = {t: {"single":local} for t in inputs}
            for t in PUBLIC & inputs.keys():
                runtimes[t]["joint"] = local
                runtimes[t]["heldout"] = local
            for r in rows:
                if r["task"] in runtimes:
                    runtimes[r["task"]][r["track"]] = local
            for scan in scans.values():
                for rec in scan["rows"].values():
                    if not rec["reason"]:
                        runtimes[rec["task"]][rec["track"]] = scan["runtime"]
            unmatched = sorted(t for t,v in runtimes.items() if
                               any(hw!=v["single"] for hw in v.values()))
            plan = dict(**header,shards=scans,cross_track_unmatched=unmatched,
                        track_runtimes=runtimes)
            if previous is not None:
                _check(previous==plan,"different import set on locked run")
            else:
                _check(not (out/"freeze.json").exists() and not (out/"progress.json").exists(),
                       "cannot introduce a new shard after scheduling")
        else:
            plan = previous
        copies = []
        for shard,scan in plan["shards"].items():
            _check(SHA.fullmatch(shard) and shard==scan["stamp"],"invalid ledger stamp")
            for key,item in scan["rows"].items():
                _check(key in owned and owned[key]["task"]==item["task"] and
                       owned[key]["track"]==item["track"],"unexpected imported key")
                prefix = "unscored/"+shard+"/" if item["reason"] else ""
                for rel,h in _files(key,item):
                    dest = _path(out,prefix+rel,create=True)
                    if dest.exists():
                        _check(digest(dest)==h,"changed imported file "+rel)
                        continue
                    _check(shard in sources, "incomplete import; remount original shards")
                    copies.append((_path(sources[shard],rel),dest,h))
        if previous is None:
            encoded = (json.dumps(plan,sort_keys=True,allow_nan=False)+"\n").encode()
            _publish(ledger,lambda f:f.write(encoded),hashlib.sha256(encoded).hexdigest())
        for source,dest,h in copies:
            with source.open("rb") as stream:
                _publish(dest,lambda f:shutil.copyfileobj(stream,f),h)
        return plan
