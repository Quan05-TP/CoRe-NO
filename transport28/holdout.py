"""Match new seven-frame observations to the four pressure archives."""
from pathlib import Path
import sys,json
import numpy as np
import h5py
from horizon27 import waves as W
from horizon27.sampling import deposit, saved, SITES
from observatory.h15.ranges import sha
from .pressure import WAVES, OFFSETS


def periodic(root,cache):
    with h5py.File(W.Reader(cache),"r") as h:
        a=h["full_trajectory"]
        if (a.shape!=(10000,1,11,128,128) or a.chunks!=(11,1,11,128,128) or
                a.dtype.str!="<f4" or a.compression!="lzf" or not a.shuffle or
                h.attrs["fixed_c"]!=1 or h.attrs["base_seed"]!=10000000):
            raise ValueError("unexpected wave archive")
        t=h["t"][4:11].astype(float)
        assert np.allclose(t,np.arange(4,11)/10)
        for i in range(48,96):
            info=a.id.get_chunk_info_by_coord((11*i,0,0,0,0))
            assert info.filter_mask==0 and info.chunk_offset==(11*i,0,0,0,0)
            yield root,i,info.byte_offset,info.size,t


def maze(root):
    from observatory.h15 import maze as M
    from continuum25.scatter import prior
    old=prior()|{r[0] for r in M.plan()}
    for c in (5,10):
        prefix=f"Maze-train-chunk_{c}-"
        assert c not in (1,2,3,4,6,7,8,9,12,13,14,15,16,17,18,19)
        assert not any(s.startswith(prefix) for s in old)
        url=M.M["prefix"]+f"chunk_{c}.hdf5"
        t=np.asarray(M.header(url)[-7:])
        for j in range(100):
            yield root,c,j,url,M.M["size"],t,prefix+f"{j:03}"


def prior(root,old):
    starts=set()
    for name in ("Periodic","Maze"):
        for top in (old,root):
            m=len(starts)
            rows=sorted((top/"index").glob(name+"*.json"))
            for f in rows:
                d=json.loads(f.read_bytes())
                assert saved(top,d["key"])
                for initial in d["facts"]["first"]:
                    if initial in starts:
                        raise ValueError(("duplicate start",f,initial))
                    starts.add(initial)
            n=528 if name=="Periodic" else 200
            assert len(starts)-m==n
            print(name,top,len(starts)-m,flush=True)


if __name__=="__main__":
    b=Path(sys.argv[1])
    old=Path(sys.argv[2])
    W.run(periodic(b/"records",b/"fm28"),W.field,3)
    W.run(maze(b/"records"),W.maze_pressure,3)
    prior(b/"records",old/"records")
