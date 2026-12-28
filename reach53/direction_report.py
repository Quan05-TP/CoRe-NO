"""Reproduce old-cohort support limits of correction and acquisition."""
from pathlib import Path
import sys
import zipfile
import json
from collections import defaultdict
import numpy as np
from .direction import grouped
from .source import SEEDS
from .archive import put,stamp
from .tables import export

COLS=("original","uniform","best_action","nonpositive","positive","signed","two_band",
      "best_positive","best_signed","best_two_band","zero_prediction")


def analyze(path,archive):
    with zipfile.ZipFile(path)as z:
        for name in ("RelayPlain","Lift"):
            for slot,seed in enumerate(SEEDS):
                weights=set()
                for tick in ("fixed","time"):
                    record=json.loads(z.read(f"diagnose53a/{name}_{tick}_{slot}.json"))
                    assert (record["method"],record["clock"],record["seed"])==(name,tick,seed)
                    assert record["archive"]==stamp(archive)
                    weights.add(record["code"])
                    for separate in (False,True):
                        for panel,gap,pitch,n,ratio,stats in grouped(record["rows"],separate):
                            assert set(COLS)==set(stats)
                            assert stats["best_action"]<=stats["original"]+1.e-12
                            assert stats["best_positive"]<=stats["positive"]+1.e-12
                            assert stats["best_positive"]<=stats["best_action"]+1.e-12
                            assert stats["positive"]<=1.+1.e-12
                            assert stats["two_band"]<=stats["signed"]+1.e-12
                            yield (name,tick,panel,gap,pitch,seed,n,ratio,*(stats[k] for k in COLS))
                assert len(weights)==1


def report(path,archive,out):
    groups=defaultdict(list)
    detail=list(analyze(path,archive))
    for row in detail:groups[row[:5]].append(row[6:])
    def summary():
        for group,data in sorted(groups.items()):
            assert len(data)==8
            yield (*group,*np.mean(data,axis=0))
    header=["method","clock","panel","gap","pitch"]
    stats=["records","spatial_full_ratio",*COLS]
    export(out/"direction_seeds.csv",[*header,"seed",*stats],detail)
    export(out/"direction.csv",header+stats,summary())
    put(out/"direction_record.json",{"measurements":stamp(archive),"results":stamp(path),
            "detail":stamp(out/"direction_seeds.csv"),"summary":stamp(out/"direction.csv")})


if __name__=="__main__":report(*map(Path,sys.argv[1:]))
