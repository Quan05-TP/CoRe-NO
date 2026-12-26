"""Shared generation on a cluster file system.

Hold one advisory lock for a single deterministic simulation block,
then publish its receipt after the data. Distinct blocks can be
computed simultaneously. Interrupted writers leave no complete receipt.
Only for files in this runtime's own directory.
"""
from pathlib import Path
import os
from hashlib import sha256
import torch
import numpy as np


def tag(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2048*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def share(root,key,produce,device,shape):
    if root is None:
        v=produce()
        assert tuple(v.shape)==shape and torch.isfinite(v).all()
        return v
    import fcntl
    dest=Path(root)/"prior"
    dest.mkdir(parents=True,exist_ok=True)
    name=dest/(key+".npy")
    marker=name.with_suffix(".sha256")
    with (dest/(key+".lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not marker.exists():
            result=produce()
            assert tuple(result.shape)==shape and result.dtype==torch.float32 and torch.isfinite(result).all()
            raw=result.detach().cpu().contiguous().numpy()
            tmp=name.with_suffix(".part")
            with tmp.open("wb") as handle:
                np.save(handle,raw,allow_pickle=False)
            digest=tag(tmp)
            os.replace(tmp,name)
            state=marker.with_suffix(".txn")
            state.write_text(digest)
            os.replace(state,marker)
            print("materialized",key,digest,flush=True)
            return result
        checksum=marker.read_text()
        assert len(checksum)==64 and tag(name)==checksum
        raw=np.load(name,allow_pickle=False)
        assert raw.shape==shape and raw.dtype==np.float32 and np.isfinite(raw).all()
        print("verified source",key,checksum,flush=True)
    return torch.from_numpy(raw).to(device)
