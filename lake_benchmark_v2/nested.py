"""Group-level plans shared by Stage 1, the second-stage trainers and their auditors."""
import hashlib
import json
import re
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

LOCO = ("loco_europe", "loco_southhem", "compat_1125")


def entity_map(bench):
    """Represent a missing lake ID by its own group. Sort by group for row-order stability."""
    ids = pd.to_numeric(bench["hl_hylak_id"].replace(r"^\s*$",pd.NA,regex=True),errors="raise")
    valid = ids.notna()
    # Some upstream group records have half-integral aggregate identifiers.
    # Preserve their exact keys so rounding cannot merge an unrelated lake.
    keys = ["lake:"+np.format_float_positional(float(v),trim="-") if ok else "group:"+str(int(g))
            for v,ok,g in zip(ids,valid,bench.group)]
    return np.asarray(keys)


def plan(bench, suite):
    keys = entity_map(bench)
    work = bench.assign(_entity=keys).sort_values("group")
    entities = work.drop_duplicates("_entity").copy()
    # A physical lake touching a held-out region belongs entirely to the held-out role.
    def any_member(flag):
        return entities._entity.isin(work.loc[flag,"_entity"])
    if suite=="compat_1125":
        entities["split"] = np.select([any_member(work.split=="target"),any_member(work.split=="validation")],
                                      ["target","validation"],default="source")
    elif suite=="loco_europe":
        entities["continent"] = np.where(any_member(work.continent=="Europe"),"Europe","other")
    elif suite=="loco_southhem":
        entities["lat"] = np.where(any_member(work.lat<0),-1,1)
    order = pd.Index(entities._entity).get_indexer(keys)
    return tuple(mask[order] for mask in _entity_plan(entities,suite))


def _entity_plan(bench, suite):
    groups = np.asarray(bench["group"], dtype=np.int64)
    folds = np.asarray(bench["fold5"])
    assert len(np.unique(groups)) == len(groups)
    if suite.startswith("outer"):
        outer = int(suite.removeprefix("outer"))
        assert 0 <= outer < 5
        te = folds == outer
        # Reserve validation groups from all four development folds. The remaining
        # four original folds define spatially grouped inner holdouts.
        va = np.zeros(len(groups), bool)
        rng = np.random.default_rng(2026 + outer)
        for f in sorted(set(folds[~te])):
            rows = np.flatnonzero(folds == f)
            rows = rows[np.argsort(groups[rows])]
            va[rng.permutation(rows)[:max(1,len(rows)//8)]] = True
        tr = ~(va | te)
    elif suite == "compat_1125":
        tr, va, te = [bench["split"].to_numpy()==k for k in ("source","validation","target")]
    else:
        if suite not in LOCO:
            raise ValueError(suite)
        te = (bench["continent"].to_numpy()=="Europe" if suite=="loco_europe"
              else bench["lat"].to_numpy()<0)
        va = ~te & (folds==0)
        tr = ~(te|va)
    assert all(m.any() for m in (tr,va,te))
    assert not ((tr&va)|(tr&te)|(va&te)).any()
    inner = np.full(len(groups),-1)
    unique = np.unique(folds[tr])
    if len(unique)==4:
        for i,f in enumerate(unique):
            inner[tr & (folds==f)] = i
    else:
        # Keep every group in one fold even when compatibility roles cut across
        # the five predefined folds.
        rows = np.flatnonzero(tr)
        rows = rows[np.argsort(groups[rows])]
        inner[np.random.default_rng(712).permutation(rows)] = np.arange(len(rows)) % 4
    assert set(inner[tr])==set(range(4))
    return tr,va,te,inner


def manifest(bench,suite):
    tr,va,te,inner = plan(bench,suite)
    def ids(m):
        return sorted(map(int,bench.loc[m,"group"]))
    entities = entity_map(bench)
    def lake_ids(mask):
        return sorted({key[5:] for key in entities[mask] if key.startswith("lake:")})
    roles = {k:lake_ids(m) for k,m in zip(("train","validation","test"),(tr,va,te))}
    overlaps = {a+"__"+b:len(set(roles[a])&set(roles[b])) for a,b in
                (("train","validation"),("train","test"),("validation","test"))}
    assert not any(overlaps.values())
    for i in range(4):
        assert set(entities[inner==i]).isdisjoint(entities[tr & (inner!=i)])
    return dict(schema=3,entity_grouped=True,hl_hylak_ids=roles,hl_hylak_id_intersections=overlaps,suite=suite,stage2_tr_groups=ids(tr),va_groups=ids(va),
                te_groups=ids(te), stage1_eligible_groups=ids(tr),
                inner=[dict(eligible_groups=ids(tr & (inner!=i)),held_groups=ids(inner==i))
                       for i in range(4)])


def validate(bench, suite, audit):
    expected = manifest(bench,suite)
    for k,v in expected.items():
        if k!="inner":
            assert audit[k]==v, (suite,k)
    hold = set(audit["va_groups"]) | set(audit["te_groups"])
    assert len(audit["inner"])==4
    for record,exp in zip(audit["inner"],expected["inner"]):
        assert all(record[k]==v for k,v in exp.items())
        fit = set(record["stage1_fit_groups"])
        assert fit and fit<=set(exp["eligible_groups"])
        assert not fit & (hold|set(exp["held_groups"]))
    full = set(audit["stage1_fit_groups"])
    assert full and full<=set(expected["stage2_tr_groups"]) and not full & hold


OUTER = tuple(f"outer{i}" for i in range(5))


def parse_folds(value):
    folds = value.split(",")
    if not folds or set(folds)-set(OUTER) or len(folds)!=len(set(folds)):
        raise ValueError("Expected distinct folds from outer0 through outer4")
    return folds


def atomic_json(path, report):
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, suffix=".v32.tmp", delete=False) as tmp:
        json.dump(report, tmp, allow_nan=False)
    Path(tmp.name).replace(path)


def result_dir(root,gate,n_steps,batch_size,lr,out_tag="nested_v3"):
    if out_tag != "nested_v3" and not re.fullmatch(r"nested_v(?:3[23]|40|50|60)(?:_[A-Za-z0-9_-]+)?", out_tag):
        raise ValueError("Invalid lake result tag")
    key = json.dumps([gate,n_steps,batch_size,lr],sort_keys=True).encode()
    return Path(root)/"results"/"lake_v2"/out_tag/hashlib.sha256(key).hexdigest()[:16]



def writable_dir(root, gate, steps, batch, lr, out_tag):
    if out_tag=="nested_v3":
        raise ValueError("Archived nested_v3 is read-only")
    folder = result_dir(root, gate, steps, batch, lr, out_tag)
    if folder.resolve().parent != (Path(root)/"results"/"lake_v2").resolve()/out_tag:
        raise ValueError("Resolved lake output escaped its tag")
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def suite_report(path, config, merge):
    if not path.exists():
        return dict(config)
    if not merge:
        raise FileExistsError(f"{path} exists; use --merge_existing to append models")
    report = json.loads(path.read_text())
    if any(report.get(k)!=v for k,v in config.items()):
        raise ValueError("Suite configuration or split manifest differs")
    return report


def write_stage_index(folder, outer):
    suites = OUTER if outer else LOCO
    with FileLock(folder/"stage_index.v32.lock"):
        reports = {s:json.loads((folder/(s+".json")).read_text()) for s in suites if (folder/(s+".json")).is_file()}
        filename = "stage2_3_fair_all_models_v32_report.json" if outer else "stage4_loco_fair_v32_report.json"
        atomic_json(folder/filename, dict(outer_folds=list(reports), folds=reports) if outer else reports)
