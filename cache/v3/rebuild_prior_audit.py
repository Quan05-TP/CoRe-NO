"""Regenerate training-fold priors and compare with the trajectories used by the main table."""
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CASES = [
    ("bench1_convdiff", "build_benchmark1_convdiff", "fit_coarse_convdiff"),
    ("bench2_stefan", "build_benchmark2_stefan", "fit_coarse_stefan"),
    ("bench3_burgers_rd", "build_benchmark3_burgers", "fit_coarse_burgers"),
]


def raw_fingerprints(raw):
    keys = sorted(raw)
    return [hashlib.sha256(b"".join(np.ascontiguousarray(raw[key][i]).tobytes() for key in keys)).hexdigest()
            for i in range(len(raw[keys[0]]))]


def audit_case(module_name, builder_name, fit_name):
    module = importlib.import_module("benchmarks." + module_name)
    fit = getattr(module, fit_name)
    calls = []

    def audited_fit(raw, *args, **kwargs):
        fingerprints = raw_fingerprints(raw)
        record = dict(eligible=fingerprints, fitted=fingerprints[:48], predicted=[])
        calls.append(record)
        solver = fit(raw, *args, **kwargs)
        predict = solver.simulate

        def audited_predict(held, *args, **kwargs):
            ids = raw_fingerprints(held)
            assert set(ids).isdisjoint(fingerprints)
            record["predicted"].append(ids)
            return predict(held, *args, **kwargs)

        solver.simulate = audited_predict
        return solver

    with patch.object(module, fit_name, audited_fit):
        data = getattr(module, builder_name)(device=torch.device("cuda"))
    assert len(calls)==5
    train = set(calls[-1]["eligible"])
    holds = [item for row in calls[:-1] for item in row["predicted"][0]]
    assert len(holds)==len(set(holds)) and set(holds)==train
    for row in calls[:-1]:
        assert len(row["predicted"])==1 and set(row["eligible"])|set(row["predicted"][0])==train
    splits = [train, *map(set, calls[-1]["predicted"])]
    assert len(splits)==4 and sum(map(len,splits))==len(set.union(*splits))

    path = ROOT / "cache" / "v3" / (data["meta"]["name"] + ".pt")
    archived = torch.load(path, weights_only=False)
    fields = ("static_inv","forcing_seq","support_vec","phys_grid","phys_hyst","u_true")
    errors = {split:{key:float(np.max(np.abs(values[key]-archived[split][key]))) for key in fields}
              for split,values in data.items() if split!="meta"}
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream,"sha256").hexdigest()
    return dict(source=module.__name__,cache_sha256=checksum,stage1_calls=calls,
                training_oof_coverage=len(holds),pairwise_entity_intersections=0,
                max_absolute_difference_from_training_cache=errors)


if __name__=="__main__":
    start = time.perf_counter()
    result = dict(device=torch.cuda.get_device_name(),benchmarks={})
    for module, builder, fit in CASES:
        result["benchmarks"][module] = audit_case(module,builder,fit)
        result["elapsed_sec"] = time.perf_counter()-start
        path = ROOT/"results"/"local_3benchmarks_v3_data_audit.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result,indent=2,allow_nan=False))
        temp.replace(path)
        print(module,result["benchmarks"][module]["max_absolute_difference_from_training_cache"],flush=True)
