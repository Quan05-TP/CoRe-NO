"""Reserve H32 pressure trajectories at the same elapsed frame indices."""
from pathlib import Path
import numpy as np
import sys
from transfer24.archive import WAVES, write, doc
SIZE = 308
OFFSETS = tuple(range(0,SIZE))

def pde(root, work, threads, previous):
    from observatory.h19 import pdegym as P
    from observatory.h20.collect import parallel
    old = set()
    raw = root/"sealed"
    previous = Path(previous)
    for k in WAVES:
        for p in (work/"h19"/k/"training").glob("*.npz"):
            with np.load(p, allow_pickle=False) as f:
                old.add(str(f["initial"]))
        for top in (work/"h19", work/"h20", previous/"CoReNO-H22"/"sealed",
                    previous/"CoReNO-H23"/"sealed", previous/"CoReNO-H24"/"sealed",
                    previous/"CoReNO-H25"/"sealed", previous/"CoReNO-H26"/"sealed", previous/"CoReNO-H28"/"sealed",
                    previous/"CoReNO-H29"/"sealed", previous/"CoReNO-H30"/"sealed",work/"h31"/"sealed"):
            for f in (top/k/"proof").glob("*.json"):
                old.add(doc(f)["initial"])
    if len(old) != 6648:
        raise ValueError(("previous starts", len(old)))
    for k in WAVES:
        file = raw/k/"shard.json"
        if not file.exists():
            tab = addresses(P,raw,k)
            write(file, dict(path=P.url(k), size=P.PDE[k][2], table=tab))
        positions = P.catalogue(raw, k)
        if sorted(map(int, positions)) != list(OFFSETS):
            raise ValueError("addresses")
        if len(set(t for g in positions.values() for t in g)) != P.PDE[k][1]*SIZE:
            raise ValueError("chunk overlap")
        audit(raw,k)
        parallel(OFFSETS, lambda i:P.sample(raw, k, i), threads)
        new = set()
        for i in OFFSETS:
            r = doc(raw/k/"proof"/f"{i}.json")
            if r["initial"] in old | new or r["global_id"] != 7008+i:
                raise ValueError(("overlap", k, i))
            new.add(r["initial"])
        print(k, len(old), len(new), flush=True)
        old |= new


def addresses(P,root,k):
    # The first two tiles of solution_2.nc begin below 128 KiB.
    # Read HDF5 chunk metadata directly, without assuming a data offset.
    import h5py
    table=P.Table(root,k)
    nt=P.PDE[k][1]
    rows={}
    with h5py.File(table,"r")as h:
        x=h["solution"]
        assert x.shape==(3504,nt,128,128) and x.chunks==(1,1,128,128)
        assert x.dtype.str=="<f4" and not x.shuffle and not x.compression and not x.fletcher32
        for index in OFFSETS:
            positions=[]
            for t in range(nt):
                key=(index,t,0,0)
                info=x.id.get_chunk_info_by_coord(key)
                assert info.chunk_offset==key and info.size==P.BLOCK and info.filter_mask==0
                positions.append(info.byte_offset)
            rows[str(index)]=positions
    return rows


def audit(root,k):
    # Compare every recorded address to the independent HDF5 raw key
    # table for the last shard. Parse only known little-endian v1
    # 4D leaves with the stored element extent. Fall closed.
    import struct
    from observatory.h19.pdegym import catalogue, PDE, url, runs, BLOCK, read, sha
    d=catalogue(root,k)
    leaves={}
    for f in sorted((root/k/"index").glob("*.npz")):
        a=read(f)
        b=a["b"].tobytes()
        if str(a["url"])!=url(k)or int(a["size"])!=PDE[k][2]or sha(b)!=str(a["sha"]):raise ValueError(k)
        if b[:6]!=b"TREE\x01\x00":continue
        for i in range(int.from_bytes(b[6:8],"little")):
            n,flag,j,t,x,y,z,address=struct.unpack_from("<II5QQ",b,24+56*i)
            if n!=BLOCK or flag or x or y or z:raise ValueError((f,i))
            leaves[j,t]=address
    for j in OFFSETS:
        if len(d[str(j)])!=PDE[k][1]:raise ValueError(j)
        for t,o in enumerate(d[str(j)]):
            if leaves[j,t]!=o or o+BLOCK>PDE[k][2]:raise ValueError((j,t,o))
    print(k,"index check",len(d)*PDE[k][1],"tiles",sum(len(runs(t))for t in d.values()),"reads")


if __name__=="__main__":
    pde(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
