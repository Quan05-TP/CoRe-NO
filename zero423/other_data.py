"""Offline compilers for the zero-interior benchmark. No downloads or training."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import date, timedelta
import tempfile
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def order(key):
    return int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], "big")


def save_split(folder, name, x, q, y, group, mask=None, **extra):
    x, q, y = (np.asarray(a, dtype=np.float32) for a in (x, q, y))
    group = np.asarray(group, dtype=str)
    n = len(x)
    require(n and y.ndim == x.ndim == 3 and y.shape[0] == n and group.shape == (n,), name)
    require(q.shape in ((n, y.shape[1], 2), (y.shape[1], 2)), "query dimension")
    require(x.shape[2] > 2 and all(np.isfinite(a[i:i+32]).all() for a in (x, q, y)
                                for i in range(0,len(a),32)), "invalid values")
    require(x[..., :2].min() >= 0 and x[..., :2].max() <= 1 and q.min() >= 0 and q.max() <= 1, "coordinates")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        require(mask.shape == y.shape[:2] and mask.any(1).all(), "invalid mask")
        extra["mask"] = mask
    require(all(not np.asarray(v).dtype.hasobject for v in extra.values()), "object array")
    path = folder / (name + ".npz")
    np.savez(path, x=x, q=q, y=y, group=group, **extra)
    return dict(x=x.shape, q=q.shape, y=y.shape, groups=len(set(group)),
                labels=int(mask.sum()) if mask is not None else n * y.shape[1], sha256=digest(path))


def publish(out, task, writer):
    # Use a private staging folder on the destination volume. Never replace a dataset.
    target = Path(out) / task
    target.parent.mkdir(parents=True, exist_ok=True)
    require(not target.exists(), f"Already exists: {target}")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / task
        folder.mkdir()
        report = writer(folder)
        groups = set()
        for name in ("train", "val", "test"):
            if (folder/name).is_dir():
                current = set(np.load(folder/name/"group.npy",allow_pickle=False))
            else:
                with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
                    current = set(f["group"])
            require(current and not groups.intersection(current), "split overlap")
            groups.update(current)
        report.update(task=task, compiler_sha256=digest(__file__))
        (folder / "provenance.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        folder.rename(target)
    print(task, json.dumps(report["splits"]), flush=True)


LAYOUTS_M = np.array([[1, 3, 5], [1, 5, 8], [1, 5, 10], [3, 7, 12],
                      [1, 8, 15], [5, 10, 20], [3, 10, 25], [1, 15, 30]], dtype=float)


def lake_layout(depths, profile_id):
    """Nominal-depth library, nearest within 50 cm. No temperatures in selection."""
    delta = np.abs(LAYOUTS_M[:, :, None] - depths)
    valid = np.flatnonzero(delta.min(2).max(1) <= .5)
    if not len(valid):
        return None
    choice = valid[order(f"lk-layout-v1-{profile_id}") % len(valid)]
    return depths[delta[choice].argmin(1)]


def lake_groups(splits, lakes, exclusions):
    # Reject ambiguous joins globally, including aliases of previously used entities.
    m = splits.merge(lakes[["group_id","lat","lon","hl_hylak_id"]],on="group_id",validate="1:1")
    require(m.entity_id.notna().all() and len(m)==len(splits)==len(lakes), "entity map")
    m["location"] = m.lat.round(3).astype(str) + "/" + m.lon.round(3).astype(str)
    bad = (~m.train_eligible | m.is_blind_holdout | m.is_europe_holdout | m.is_event_holdout |
           m.entity_id.isin(exclusions))
    for col in ["hl_hylak_id","location"]:
        bad |= m.groupby(col).entity_id.transform("nunique").gt(1)
    return m[~m.entity_id.isin(m.loc[bad,"entity_id"])][["group_id","entity_id"]]


def lake_split(entity):
    k = order(f"lk-spatial-v1-{int(entity)}") % 100
    return "train" if k < 70 else "val" if k < 85 else "test"


def lake(args, folder):
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    root = args.raw
    refs = json.loads(args.exclusions.read_text(encoding="utf-8-sig"))
    exclusions = set(refs["exclude_entity_ids"])
    require(len(exclusions)==150, "development exclusions")
    files = ["all13k_profiles_packed.pt","profiles.parquet","lakes.parquet","splits.parquet"]
    hashes = {name:digest(root/name) for name in files}
    hashes["meteorology_full10_13k.npz"] = digest(args.met)
    require(hashes==refs["input_hashes"], "source version mismatch")
    ps, ls, sp = (pd.read_parquet(root/f) for f in files[1:])
    allowed = lake_groups(sp, ls, exclusions)
    ok = (ps.train_eligible & (ps.time_split=="discovery") & ps.one_site &
          ~ps.exceeds_known_site_depth & ~ps.duplicated(["group_id","site_id","day"],keep=False))
    p = ps[ok].merge(allowed, on="group_id", validate="m:1").merge(
        ls[["group_id","lat","lon","elev_v6_m"]],on="group_id",validate="m:1").sort_values("profile_id")
    d = torch.load(root/files[0], map_location="cpu", weights_only=True, mmap=True)
    for col,key in [("group_id","prof_group"),("day","prof_day"),("site_id","prof_site"),
                    ("original_depth_start","prof_starts"),("original_depth_end","prof_ends")]:
        require(np.array_equal(p[col],d[key].numpy()[p.profile_id]),col)
    depth, temp = d["depth"].numpy(), d["temp"].numpy()
    with np.load(args.met, allow_pickle=False) as raw:
        w, sites, lat, lon, sw = [raw[k] for k in ["weather_daily_i2","site_cell_idx","cell_lats","cell_lons","dswrf"]]
        months = {str(m):i for i,m in enumerate(raw["months"])}
    start = date(1950,1,1)
    by_day = {}
    splits = {k:[] for k in ("train","val","test")}
    for r in p.itertuples():
        a,b = r.original_depth_start,r.original_depth_end
        z = depth[a:b].astype(float)
        candidates = np.unique(z[(z>0) & np.isfinite(z)])
        if len(candidates)<8 or np.ptp(candidates)<5 or (candidates>6).sum()<3:
            continue
        locations = lake_layout(candidates,r.profile_id)
        if locations is None:
            continue
        split = lake_split(r.entity_id)
        # Only test scoring reads all native query labels. Training and validation
        # quality checks touch the three authorized measurements exclusively.
        if split=="test":
            locations = candidates
        observations = np.array([temp[a:b][z==h].mean() for h in locations])
        if not (np.isfinite(observations)&(observations>=-3)&(observations<=45)).all():
            continue
        j,cell = r.day+7305,int(sites[r.site_id])
        require(90<=j<=len(w) and 0<=cell<w.shape[1],"date or station")
        require(abs(lat[cell]-r.lat)<1.26 and abs((lon[cell]-r.lon+180)%360-180)<1.26,"weather cell")
        if j not in by_day:
            days = [start + timedelta(days=k) for k in range(j-90,j)]
            by_day[j] = (np.array([months[str(t.replace(day=1)-timedelta(days=1))[:7]] for t in days]),
                         np.array([t.timetuple().tm_yday-1 for t in days])*2*np.pi/365.25)
        mids, phase = by_day[j]
        daily = w[j-90:j,cell,:].astype(np.float32)/10
        require(np.abs(daily).max()<100,"weather out of range")
        x = np.column_stack([np.linspace(0,1,90),np.full(90,.5),daily,sw[mids,cell],
                             np.cos(phase),np.sin(phase),np.tile([r.lat,r.lon,r.elev_v6_m],(90,1))])
        splits[split].append((x.astype("f4"),locations,observations,str(r.entity_id),
                              r.profile_id,r.group_id,cell))
    report = {}
    for name, values in splits.items():
        require(len(values)>0, f"empty {name}")
        n,k = len(values),max(len(v[1]) for v in values)
        x = np.stack([v[0] for v in values])
        queries = np.zeros((n,k,2),"f4")
        y = np.zeros((n,k,1),"f4")
        mask = np.zeros((n,k),bool)
        for i,(_,l,t,*_) in enumerate(values):
            queries[i,:len(l),0] = .5
            queries[i,:len(l),1] = l/(l+10.)
            y[i,:len(t),0] = t
            mask[i,:len(t)] = True
        if name!="test":
            require(k==3 and mask.all(),"source label count")
        report[name] = save_split(folder,name,x,queries,y,[v[3] for v in values],mask if name=="test" else None,
            profile_id=np.array([v[4] for v in values]),station_group=np.array([v[5] for v in values]),
            weather_cell=np.array([v[6] for v in values]))
    return dict(splits=report,source_sha256=hashes,exclusions_sha256=digest(args.exclusions),
        scope="Retrospective discovery-only grouped split. Earlier held-out entities and 150 pilot entities excluded.",
        layouts_m=LAYOUTS_M.tolist(),features=["time","constant","air_C","wind_u","wind_v","prior_month_shortwave",
              "cos_doy","sin_doy","latitude","longitude","elevation_m"],
        queries="constant 0.5, depth_m/(depth_m+10)",target="temperature_C",
        scoring="Native depth observations only. Equal-weight profiles, station groups, entities; cluster by weather cell for sensitivity.")


OBS_VIEWS = {"OP":("poisson","ell0025"), "OD":("darcy","ell009"), "ON":("ns","ell0025")}
OBS_BASE = "https://huggingface.co/datasets/ru1ch3n/PDE-OBS/resolve/"
OBS_REV = "2f76db925083d1d9d17712dd8aa14b08b28406bd"
OBS_DIGESTS = ("23aa44b53df1438b7827a9ff596bc1634341393db624ef8f0da235b12c9fc60d",
               "bae5ac51afa8648dd5f673fe446b7787096443f73ceb4e72f07186341645cee7")


def cached_file(root, relpath, expected, fetch, size=None):
    """Pinned public HF archive only. Digest-check partials before publishing."""
    from time import sleep
    path = root / relpath
    require(path.resolve().is_relative_to(root.resolve()), "path escaped cache")
    if path.exists():
        require(digest(path)==expected, f"Hash mismatch: {path}")
        return path
    if not fetch:
        raise FileNotFoundError(f"{path} absent, run with --download")
    import requests
    path.parent.mkdir(parents=True, exist_ok=True)
    for trial in range(4):
        tmp = None
        try:
            with requests.get(OBS_BASE+OBS_REV+"/october2026/"+relpath,stream=True,timeout=(20,90)) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
                    tmp = Path(f.name)
                    for chunk in response.iter_content(256*1024):
                        f.write(chunk)
                        require(f.tell()<=(size or 2_000_000),f"Oversized {path}")
            require((size is None or tmp.stat().st_size==size) and digest(tmp)==expected,
                    f"Bad size/hash: {path}")
            os.replace(tmp,path)
            return path
        except requests.RequestException as err:
            if trial==3:
                raise RuntimeError(f"Cannot fetch {relpath}: {type(err).__name__}") from None
            sleep(2**trial)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def obs_shards(args):
    from concurrent.futures import ThreadPoolExecutor
    root = args.raw/"october2026"
    key, ell = OBS_VIEWS[args.task]
    ds = f"v2_{key}_{ell}_ref128"
    view = ds + ("__t4" if key=="ns" else "")
    refs = []
    for part,h in enumerate(OBS_DIGESTS,1):
        manifest = cached_file(root,f"data_manifest.part-{part}.json",h,args.download)
        refs.extend(json.loads(manifest.read_text(encoding="utf8"))["shards"])
    splits = {"train":"train","val":"validation","test":"test"}
    if args.confirm:
        require(not args.diagnostic, "confirm not available for diagnostics")
        splits["confirm"] = "confirm"
    groups = {}
    for i,(split,raw_name) in enumerate(splits.items()):
        branch = "v2-confirm" if split=="confirm" else "v2"
        paths = [r for r in refs if r["path"].startswith(f"{branch}/{view}/")
                 and Path(r["path"]).parts[3]==raw_name]
        require(len(paths)==dict(train=360,val=36,test=72,confirm=24)[split], f"missing {view}/{raw_name} shards")
        if args.diagnostic:
            # Smoke bundle is deliberately made from training parents only.
            paths = [r for r in refs if r["path"] == f"v2/{view}/low/train/part_{i*25:05d}.h5"]
            require(len(paths)==1,"diagnostic shard")
        groups[split] = sorted(paths,key=lambda r:r["path"])
    def get(r):
        return cached_file(root,r["path"],r["sha256"],args.download,r["bytes"])
    total = sum(r["bytes"] for g in groups.values() for r in g)
    print(view,total,"raw bytes",flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k in groups:
            done = []
            for item in pool.map(get,groups[k]):
                done.append(item)
                if len(done)%8==0 or len(done)==len(groups[k]):
                    print(view,k,"shards",len(done),"/",len(groups[k]),flush=True)
            groups[k] = done
    return ds,groups


def obs_index(protocol, key, parent):
    """PDE-OBS rev8k-v2 128x128, replicate 0. See OTHER.md for contracts."""
    rows = np.arange(128) if key=="ns" else np.arange(1,127)
    candidates = (128*rows[:,None]+rows).ravel()
    family,k = protocol[0],int(protocol[1:])
    def random(name,*extra):
        seed = order(json.dumps(["rev8k-v2/mask_order",name,key,parent,0,128,*extra],
                                separators=(",",":")))
        return np.random.Generator(np.random.PCG64(seed))
    r = random(family)
    if family=="U":
        selected = r.permutation(candidates)[:k]
    elif family=="L" and k%64==0:
        selected = np.concatenate([128*j+random("L-row",int(j)).permutation(rows)[:64]
                                   for j in r.permutation(rows)[:k//64]])
    elif family=="G" and k==256:
        centers = rows[np.floor((np.arange(16)+.5)*len(rows)/16).astype(int)]
        selected = (128*centers[:,None]+centers).ravel()
    elif family=="C":
        anchors = r.uniform(low=rows[0],high=rows[-1],size=(4,2))
        coords = np.column_stack(divmod(candidates,128))
        kernel = (-.5*((coords[:,None,:]-anchors)/(128*.08))**2).sum(axis=2)
        weights = np.logaddexp.reduce(kernel,axis=1)
        u = np.clip(r.random(len(candidates)),np.finfo(float).tiny,1-np.finfo(float).eps)
        selected = candidates[np.lexsort((candidates,np.log(-np.log(u))-weights))[:k]]
    else:
        raise ValueError(protocol)
    require(len(np.unique(selected))==k,protocol)
    return np.sort(selected)


def obs(args,folder):
    import h5py
    ds,groups = obs_shards(args)
    key,ell = OBS_VIEWS[args.task]
    ns = key=="ns"
    yy,xx = np.indices((128,128),dtype="f4")
    q = np.column_stack([xx.ravel(),yy.ravel()])/(128 if ns else 127)
    report,views = {},{}
    for split,files in groups.items():
        extent = 25*len(files)
        groups_in_part = []
        masks = ["U256"]+(["C256","L256","G256","U1024"] if split in ("test","confirm") else [])
        samples = {name:np.empty((extent,int(name[1:]),3),dtype="f4") for name in masks}
        # Memory-map the largest 1.8 GB label array, checking finiteness by batch.
        temp = folder/("tmp_"+split+".npy")
        outputs = np.lib.format.open_memmap(temp,mode="w+",dtype="f4",shape=(extent,128**2,3 if ns else 1))
        for path in files:
            rawsplit = path.parent.name
            regime = path.parent.parent.name
            with h5py.File(path,"r") as f:
                require(f["trajectory"].shape==(25,4 if ns else 1,128,128,1), "V2 trajectory shape")
                for i,meta in enumerate(f["metadata"]):
                    md = json.loads(meta)
                    parent = md["parent_id"]
                    position = int(path.stem.split("_")[1])+i
                    require(md["split"]==rawsplit and md["tier"]=="rev8k-v2" and md["dataset_id"]==ds
                            and parent==f"rev8k-v2/{key}/{regime}/{position:05d}"
                            and md["sample_id"]==parent+"/"+ell,"wrong V2 parent")
                    data = f["trajectory"][i,...,0].reshape(4 if ns else 1,-1)
                    require(np.isfinite(data).all(),"invalid field")
                    row = len(groups_in_part)
                    groups_in_part.append(parent)
                    for name,pack in samples.items():
                        idx = obs_index(name,key,parent)
                        pack[row,:,:2] = q[idx]
                        pack[row,:,2] = data[0,idx]
                    outputs[row] = data[int(ns):].T
        require(len(set(groups_in_part))==extent,"missing V2 parents")
        report[split] = save_split(folder,split,samples.pop("U256"),q,outputs,groups_in_part)
        del outputs
        temp.unlink()
        for name,array in samples.items():
            path = folder/(("confirm_" if split=="confirm" else "")+"view_"+name+".npz")
            np.savez(path,x=array,group=np.asarray(groups_in_part))
            views[path.name] = digest(path)
    return dict(splits=report,dataset=ds,revision=OBS_REV,manifests_sha256=OBS_DIGESTS,views=views,
                diagnostic=args.diagnostic,scope="Only training parents, no official evaluation" if args.diagnostic
                else "V2 Oct 2026. Replicate 0, U256. Static solution or vorticity frames 1-3.")


AIR_TASKS = {"AR":"reynolds","AR0":"reynolds","AA":"aoa","AG":"full","AF":"full"}


def air_case(name):
    a = name.split("_")
    require(len(a) in (7,8) and a[:2]==["airFoil2D","SST"],"unrecognised airfoil case")
    speed,angle,*shape = map(float,a[2:])
    require(all(np.isfinite([speed,angle,*shape])) and speed>0, "bad case parameters")
    alpha = np.deg2rad(angle)
    geometry = "/".join([str(len(shape)+1)]+[repr(v) for v in shape])
    return geometry, speed*np.array([np.cos(alpha),np.sin(alpha)])


def air_partition(manifest,task):
    prefix = AIR_TASKS[task]
    train,test = (sorted(manifest[f"{prefix}_{s}"]) for s in ("train","test"))
    names = train + test
    require(len(set(names))==len(names) and len(train)>0 and len(test)>0,"airfoil manifest")
    geom = {n:air_case(n)[0] for n in names}
    if task=="AG":
        train = [n for n in names if geom[n].startswith("4/")]
        test = [n for n in names if geom[n].startswith("5/")]
        require(len({geom[n] for n in train})>=10 and len({geom[n] for n in test})>=10,
                "insufficient NACA family coverage")
    # Validation is disjoint by geometry within the official training subset.
    # Official Re and AoA splits can share a shape, not an operating point.
    uniq = sorted({geom[n] for n in train},key=lambda g:order("air-val-v1-"+g))
    v = set(uniq[:max(1,len(uniq)//10)])
    result = {"train":[n for n in train if geom[n] not in v],
              "val":[n for n in train if geom[n] in v],"test":test}
    require(all(len(g)>0 for g in result.values()), "empty air split")
    return result


def air_xy(xy):
    # Affine box leaves margin for crinkle cells retained outside the clipping box.
    a = (xy+np.array([3.,2.]))/np.array([8.,4.])
    require(np.isfinite(a).all() and a.min()>=0 and a.max()<=1,"coordinates outside fixed physical box")
    return a


def wall_tokens(p,normals,u,tapped):
    # Use face normals to separate sides on the cropped, chord-aligned mesh.
    # Both orientation conventions are handled. Select the first side consistently.
    selected = []
    for side in (normals[:,1]>=0,normals[:,1]<0):
        half = np.flatnonzero(side)
        require(len(half)>=8,"too few wall samples on one side")
        half = half[np.argsort(p[half,0],kind="stable")]
        length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p[half],axis=0),axis=1))]
        require(length[-1]>0,"zero-length airfoil")
        # 120 arclength samples put the eight tap centres at samples 7,22,...,112.
        distances = (np.arange(120)+.5)*length[-1]/120
        selected.extend(half[np.abs(length[:,None]-distances).argmin(0)])
    select = np.asarray(selected)
    x = np.zeros((len(select),9),dtype=np.float32)
    x[:,:2],x[:,2],x[:,3:5],x[:,5:7] = air_xy(p[select]),1,u,normals[select]
    idx = np.arange(7,len(select),15) if tapped else np.empty(0,dtype=int)
    require(len(np.unique(select[idx]))==len(idx),"duplicate pressure tap")
    x[idx,7] = 1.
    return x,idx,select[idx]


def air_core(p):
    return (p[:,0]>=-.5)&(p[:,0]<=1.5)&(np.abs(p[:,1])<=.3)


def source_nodes(p,wall):
    """Select 256 distinct physical positions entirely outside the permanent core."""
    from scipy.spatial import cKDTree
    i = np.flatnonzero(~(air_core(p)|wall))
    require(len(i)>=256,"too few airfoil coordinates")
    xx,yy=np.meshgrid(np.linspace(-1.85,3.85,16),np.linspace(-1.4,1.4,16))
    choices=cKDTree(p[i]).query(np.column_stack([xx.ravel(),yy.ravel()]),k=256)[1]
    selected=[]
    seen=set()
    for row in choices:
        pick=next(int(i[j]) for j in row if int(i[j]) not in seen)
        selected.append(pick)
        seen.add(pick)
    return np.asarray(selected)


def vtk_array(piece,section,name):
    """Read the inline VTK zlib blocks used by the original AirfRANS archive."""
    import base64,zlib
    elem = piece.find(f"{section}/DataArray[@Name='{name}']")
    require(elem is not None and elem.get("format")=="binary","missing inline array "+name)
    dtype = {"Float32":"<f4","Float64":"<f8","Int64":"<i8","UInt8":"u1"}[elem.get("type")]
    value="".join(elem.text.split())
    count,chunk,last = np.frombuffer(base64.b64decode(value[:16]),dtype="<u4").astype(int)
    require(0<count<=2000 and chunk==32768 and 0<=last<=chunk,"unexpected VTK block size")
    end=4*((4*(3+count)+2)//3)
    sizes=np.frombuffer(base64.b64decode(value[:end]),dtype="<u4")[3:]
    blob=base64.b64decode(value[end:],validate=True)
    require(len(sizes)==count and sizes.sum()==len(blob),"compressed length")
    parts=[]
    start=0
    for size in sizes.tolist():
        d=zlib.decompressobj()
        block=d.decompress(blob[start:start+size],int(chunk)+1)
        require(d.eof and len(block)<=chunk,"invalid block")
        parts.append(block)
        start+=size
    require(all(len(part)==chunk for part in parts[:-1]) and len(parts[-1])==(last or chunk),"bad block length")
    data=np.frombuffer(b"".join(parts),dtype=dtype)
    components=int(elem.get("NumberOfComponents",1))
    return data if components==1 else data.reshape(-1,components)


def air_piece(file):
    import xml.etree.ElementTree as ET
    require(file.stat().st_size<=18_000_000,"nonstandard file size")
    doc=ET.parse(file).getroot()
    require(doc.get("byte_order")=="LittleEndian" and doc.get("header_type")=="UInt32"
            and doc.get("compressor")=="vtkZLibDataCompressor","not the official VTK format")
    pieces=doc.findall("./*/Piece")
    require(len(pieces)==1,"one mesh required")
    return pieces[0]


def air_count(path):
    import re
    with path.open("rb") as f:
        count = re.search(rb'<Piece NumberOfPoints="([0-9]+)"',f.read(4096))
    require(count and 0<int(count[1])<1_000_000,"nonstandard VTK header")
    return int(count[1])


def air_nodes(p,nodes,offsets):
    """One third or quarter of each incident triangle/quad area per node."""
    sizes = np.diff(np.r_[0,offsets])
    require(offsets[-1]==len(nodes) and np.isin(sizes,[3,4]).all() and
            nodes.min()>=0 and nodes.max()<len(p),"unsupported connectivity")
    successor = np.arange(1,len(nodes)+1)
    successor[offsets-1]=offsets-sizes
    x,y=p[nodes].T
    cross=x*y[successor]-y*x[successor]
    a=np.abs(np.add.reduceat(cross,offsets-sizes))*.5
    areas = np.bincount(nodes,weights=np.repeat(a/sizes,sizes),minlength=len(p))
    require((areas>=0).all() and areas.sum()>0 and len(areas)==len(p),"bad area weights")
    return areas


def air_mesh(root,name,task,part):
    from scipy.spatial import cKDTree
    geo,u=air_case(name)
    vol = air_piece(root/name/(name+"_internal.vtu"))
    surf = air_piece(root/name/(name+"_aerofoil.vtp"))
    p = np.asarray(vtk_array(vol,"Points","Points")[:,:2],dtype=float)
    wall_p = np.asarray(vtk_array(surf,"Points","Points")[:,:2],dtype=float)
    normals = np.asarray(vtk_array(surf,"PointData","Normals")[:,:2],dtype=float)
    x,rows,taps = wall_tokens(wall_p,normals,u,task in ("AA","AG","AR"))
    if len(rows):
        x[rows,8] = vtk_array(surf,"PointData","p")[taps]
    # The official helper infers surface by inspecting velocity. Keep hidden
    # interior labels out of both wall identification and position selection.
    dist,nearest = cKDTree(p).query(wall_p)
    require(dist.max()<1e-5, "wall nodes do not match volume")
    wall = np.zeros(len(p),dtype=bool)
    wall[nearest] = True
    if task=="AF":
        idx = np.arange(len(p))
    elif part=="test":
        idx = np.flatnonzero(~wall)
    else:
        idx = source_nodes(p,wall)
    y = np.column_stack((vtk_array(vol,"PointData","U")[idx,:2],vtk_array(vol,"PointData","p")[idx],
                         vtk_array(vol,"PointData","nut")[idx]))
    q = air_xy(p[idx])
    weight = air_nodes(p,vtk_array(vol,"Cells","connectivity"),vtk_array(vol,"Cells","offsets"))[idx]
    core = air_core(p[idx]) & ~wall[idx]
    if task!="AF":
        require(core.any() if part=="test" else not core.any(), "permanent core violation")
    require(all(np.isfinite(a).all() for a in (x,y,weight)),"airfoil nonfinite")
    return x,q,y,weight,core,wall[idx],geo


def air(args,folder):
    manifest = args.raw/"manifest.json"
    parts = air_partition(json.loads(manifest.read_text(encoding="utf8")),args.task)
    require(sum(map(len,parts.values()))==1000,"expected 1000 official AirfRANS cases")
    report,source_hashes = {},{}
    for part,names in parts.items():
        n=len(names)
        x=np.empty((n,240,9),dtype="f4")
        sparse = part!="test" and args.task!="AF"
        # Pre-size ragged label arrays without looking at their values.
        k = 256 if sparse else max(air_count(args.raw/name/(name+"_internal.vtu")) for name in names)
        where = folder/part
        where.mkdir()
        specs = {"q":(2,),"y":(4,),"weight":(),"mask":(),"wall":(),"core":()}
        bank = {name:np.lib.format.open_memmap(where/(name+".npy"),mode="w+",
                    dtype=bool if name in ("mask","wall","core") else "f4",shape=(n,k,*tail))
                for name,tail in specs.items()}
        geometry=[]
        for i,name in enumerate(names):
            for file in (name+"_internal.vtu",name+"_aerofoil.vtp"):
                source_hashes[name+"/"+file] = digest(args.raw/name/file)
            x[i],q,y,w,core,wall,geo=air_mesh(args.raw,name,args.task,part)
            geometry.append(geo)
            for key,values in (("q",q),("y",y),("weight",w),("mask",True),("wall",wall),("core",core)):
                bank[key][i,:len(q)] = values
                bank[key][i,len(q):] = 0
            if (i+1)%100==0:
                print(part,i+1,n,flush=True)
        group = np.array(geometry if args.task=="AG" else names)
        for key,v in (("x",x),("group",group),("geometry",geometry),("case",names)):
            np.save(where/(key+".npy"),np.asarray(v),allow_pickle=False)
        count = int(bank["mask"].sum())
        del bank
        report[part] = dict(x=x.shape,q=(n,k,2),y=(n,k,4),labels=count,groups=len(set(group)),
            sha256={p.name:digest(p) for p in sorted(where.glob("*.npy"))})
        if part=="test" and args.task in ("AR","AG","AA"):
            without=x.copy()
            without[:,:,7:]=0.
            np.savez(folder/"view_NoTaps.npz",x=without,group=group)
    return dict(splits=report,manifest_sha256=digest(manifest),
        input_sha256=source_hashes,views={p.name:digest(p) for p in folder.glob("view_*.npz")},
        source_labels="All nodes" if args.task=="AF" else "256 outside central region",
        scope="Geometry-token adaptation with official splits except AG. AF uses all node targets but compressed geometry inputs.",
        columns=["x","y","wall","inflow_u","inflow_v","normal_x","normal_y","tap","pressure"],
        targets=["velocity_x","velocity_y","pressure_over_density","turbulent_kinematic_viscosity"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True,help="Root directory containing task subfolders")
    p.add_argument("--raw",type=Path,required=True,help="Local source data")
    sub = p.add_subparsers(dest="task",required=True)
    lk = sub.add_parser("LK")
    lk.add_argument("--met",type=Path,required=True)
    lk.add_argument("--exclusions",type=Path,required=True)
    lk.set_defaults(compiler=lake)
    for key in AIR_TASKS:
        sub.add_parser(key).set_defaults(compiler=air)
    for key in OBS_VIEWS:
        parser = sub.add_parser(key)
        parser.add_argument("--download",action="store_true")
        parser.add_argument("--workers",type=int,choices=range(1,9),default=4)
        parser.add_argument("--diagnostic",action="store_true")
        parser.add_argument("--confirm",action="store_true")
        parser.set_defaults(compiler=obs)
    args = p.parse_args()
    if getattr(args,"diagnostic",False):
        args.out = args.out/"diagnostic"
    publish(args.out,args.task,lambda folder:args.compiler(args,folder))


if __name__=="__main__":
    main()
