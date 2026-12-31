"""H165. Look up only the pinned archive metadata and file sizes for the alternate recordings."""
import sys
from pathlib import Path
from . import fetch153 as f
from .registry import ar


def listall(home):
    p=home/"sources153"/"apemodel.json"
    d=ar.get(p)
    assert d["id"]==f.REPO and d["sha"]==f.REV
    return [z for z in d["siblings"]if not "_test_" in z["rfilename"] and z["rfilename"].endswith(".npy")]


if __name__=="__main__":
    print([(x["rfilename"],x.get("size"))for x in listall(Path("."))])
