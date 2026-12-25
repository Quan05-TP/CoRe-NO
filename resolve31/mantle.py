"""Curate three physical rates on the unused GeoSim train files.

Liu et al. (2026), GeoSim, https://doi.org/10.5281/zenodo.24051319,
CC BY 4.0. Derived observations and increments only. Keep raw data
outside the source tree and out of the reader packet.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import zlib
import h5py
import numpy as np
from inverse29.sampling import deposit, saved, uniform
from inverse29.periodic import pull
from observatory.h15.rbc import Index
from observatory.h15.ranges import put, sha

ORIGINS = {1:(40,60,80),2:(46,78,108)}
STEPS = (.5,1.,1.5)
SCHEMA = {
    1: (97,(7,13,16,16),"gzip",2592093922,"1e83e087140962fd8863caf334e2ee16"),
    2: (103,(4,16,128,128),None,5888993756,"16cd566e97d4f18d233c060bd049af34")
}


class Data(Index):
    def __init__(self, base, k):
        self.folder = base/"mantle"/f"geosim_plume{k}_train_128x128_norm.hdf5"
        self.url = "https://zenodo.org/api/records/24051319/files/"+self.folder.name+"/content"
        self.size = SCHEMA[k][3]
        self.pos = self.calls = 0


def table(data, k):
    n, shape, kind = SCHEMA[k][:3]
    with h5py.File(data, "r") as h:
        z = h["tk"]
        assert z.shape == (n,97 if k==1 else 131,128,128) and z.chunks == shape
        assert z.dtype.str == "<f4" and z.compression == kind
        assert not z.shuffle and not z.fletcher32
        assert z.id.get_create_plist().get_nfilters() == int(k==1)
        assert z.id.get_num_chunks() == (7168 if k==1 else 234)
        entries = [z.id.get_chunk_info(j) for j in range(z.id.get_num_chunks())]
        assert all(not q.filter_mask for q in entries)
        grid = [h[n+"-coordinate"][()] for n in "xy"]
        for g in grid:
            assert g.shape == (128,) and np.diff(g).min()>0
            assert np.ptp(np.diff(g)) < 1.e-6 and 0. <= g.min() < g.max() <= 1.
        t = h["t-coordinate"][()].astype(float)
        assert t.shape == (n,97 if k==1 else 131) and np.diff(t).min()>0
        return sorted((q.byte_offset, q.size, q.chunk_offset) for q in entries), t, grid


def ranges(entries):
    s, e = 0, 0
    units = []
    for p, length, ij in entries:
        assert p>=e
        if not units or p-e>8192 or p+length-s>(1<<22):
            if units:
                yield s, e, units
            s, units = p, []
        e = p+length
        units.append((p,length,ij))
    yield s,e,units


def load(data, k, workers):
    tab,t,grid = table(data,k)
    n, shape, kind = SCHEMA[k][:3]
    def get(args):
        lo,hi,units = args
        path = data.folder/"blocks"/f"{lo}_{hi}"
        if not path.exists():
            raw = pull(data.url,lo,hi-lo,data.size)
            put(path,raw)
        b = path.read_bytes()
        assert len(b) == hi-lo
        return lo,units,b
    todo = list(ranges(tab))
    print("group",k,len(todo),"requests",sum(e-p for p,e,_ in todo),"bytes",flush=True)
    # Limit in-flight byte ranges and retain no more than one case in RAM.
    a = np.full((n,97 if k==1 else 131,128,128),np.nan,"<f4")
    blocks = []
    with ThreadPoolExecutor(workers) as pool:
        for j in range(0,len(todo),2*workers):
            for lo, units, b in pool.map(get,todo[j:j+2*workers]):
                for p,length,ij in units:
                    raw = b[p-lo:p-lo+length]
                    d = np.frombuffer(zlib.decompress(raw) if kind else raw,"<f4").reshape(shape)
                    bounds = tuple(slice(i,i+s) for i,s in zip(ij,shape))
                    v = a[bounds]
                    assert np.isnan(v).all()
                    v[...] = d[tuple(slice(m) for m in v.shape)]
                    blocks.append([p,length,list(ij),sha(raw)])
            if j%(16*workers)==0:print("group",k,len(blocks),"of",len(tab),flush=True)
    if not np.isfinite(a).all():
        raise ValueError("missing cells")
    return a,t,[sha(z.tobytes()) for z in grid],blocks


def indices(t,ORIGIN):
    # Exact target-grid dates. No interpolation across the observation cut.
    refs = np.arange(-4,3)
    dates = np.array([t[c]+s*refs for c in ORIGIN for s in STEPS])
    if dates.min()<t[0] or dates.max()>t[-1]:
        raise ValueError("extrapolation")
    right = np.searchsorted(t,dates)
    left = np.where(t[right]==dates,right,right-1)
    assert np.min(left)>=0
    w = (dates-t[left])/np.where(left==right,1.,t[right]-t[left])
    origin = np.repeat(ORIGIN,len(STEPS))[:,None]
    assert np.all(right[:,:5]<=origin)
    assert np.all(left[:,5:]>=origin)
    np.testing.assert_allclose((1.-w)*t[left]+w*t[right],dates,atol=1.e-10,rtol=0.)
    return left,right,w,dates


def build(base,k,workers):
    ORIGIN=ORIGINS[k]
    key = f"Mantle{k}"
    store = base/"records"
    if saved(store,key):
        return
    remote = Data(base,k)
    a,t,g,b = load(remote,k,workers)
    q = uniform(128)
    cases, times, ids, first = [], [], [], []
    for j,(u,row) in enumerate(zip(a,t)):
        i,h,v,dates = indices(row,ORIGIN)
        y = q@u@q.T
        cases.extend(y[i]+v[...,None,None]*(y[h]-y[i]))
        first.append(sha(u[0].tobytes()))
        times.extend(dates)
        ids.extend(f"{key}-{j:02}-{c}-{s}" for c in ORIGIN for s in STEPS)
    deposit(store,key,cases,ids,np.array(times),url=remote.url,md5_published=SCHEMA[k][4],
            tile_hashes=b,clock=t.tolist(),coordinates=g,first=first,origins=ORIGIN,steps=STEPS)
    print("saved",key,len(cases),len(set(first)),"distinct starts",flush=True)


if __name__ == "__main__":
    for k in ([int(sys.argv[3])] if len(sys.argv)>3 else SCHEMA):
        build(Path(sys.argv[1]),k,int(sys.argv[2]))
