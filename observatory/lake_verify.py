"""Independent hierarchy audit and post-hoc matched ExtraTrees analysis.

Run with python -B -m observatory.lake_verify --raw <source> --out <lake>.
Requires the original seal, scores and packed profiles. The extra comparisons
are secondary and leave the frozen predictions and original score files intact.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd
import torch


def require(value, why):
    if not value:
        raise ValueError(why)


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path, bits):
    if path.exists():
        require(path.read_bytes()==bits, "changed audit result")
    else:
        path.write_bytes(bits)


def references(raw, grid, archive_hash):
    # Native-depth averages computed independently from profile offsets.
    require(pin(raw)==archive_hash, "archive hash")
    src = torch.load(raw,map_location="cpu",weights_only=True,mmap=True)
    target = np.empty(len(grid))
    for ident,g in grid.groupby("profile"):
        a,b = int(src["prof_starts"][ident]),int(src["prof_ends"][ident])
        require(g.group.nunique()==1 and int(src["prof_group"][ident])==g.group.iloc[0],
                "unknown profile or station")
        depth = src["depth"][a:b].numpy().astype(float)
        j = np.flatnonzero((depth>6)&np.isfinite(depth))
        unique, i = np.unique(depth[j],return_inverse=True)
        values = src["temp"][a:b].numpy()[j].astype(float)
        means = np.bincount(i,weights=values)/np.bincount(i)
        np.testing.assert_array_equal(unique,g.z.to_numpy())
        target[g.index] = means
    return target


def reduce_errors(meta, losses):
    frame = losses.join(meta[["entity","group","profile"]])
    return (frame.groupby(["entity","group","profile"]).mean()
            .groupby(level=[0,1]).mean().groupby(level=0).mean())


def contrasts(subset, errors, clusters):
    rows = []
    for comparator in ("Zero","Fixed1","Fixed3","Random","Variance"):
        a = errors["Fixed5_ExtraTrees"].to_numpy()
        b = errors[comparator+"_ExtraTrees"].to_numpy()
        ratio = 100*(1-np.sqrt(a.mean()/b.mean()))
        record = dict(subset=subset, model="Fixed5_ExtraTrees", control=comparator+"_ExtraTrees",
                      n=len(errors), model_rmse=float(np.sqrt(a.mean())),
                      control_rmse=float(np.sqrt(b.mean())), gain_pct=float(ratio),
                      wins=int((a<b).sum()), ties=int((a==b).sum()))
        for key,labels in (("lake",np.arange(len(a))), ("weather",clusters)):
            # Draw cluster indices, independently of the multinomial implementation.
            _, codes = np.unique(labels,return_inverse=True)
            aa = np.bincount(codes,weights=a)
            bb = np.bincount(codes,weights=b)
            idx = np.random.default_rng(20621).integers(0,len(aa),size=(10000,len(aa)))
            delta = 100*(1-np.sqrt(aa[idx].sum(1)/bb[idx].sum(1)))
            record[key+"_lo95"],record[key+"_hi95"] = np.quantile(delta,[.025,.975])
        rows.append(record)
    return rows


def verify(raw,out):
    seal = json.loads((out/"seal.json").read_bytes())
    audit = json.loads((out/"audit.json").read_bytes())
    require(pin(out/"seal.json")==audit["seal_sha256"],"seal")
    for name,digest in {**seal,**audit["scored"]}.items():
        require(pin(out/name)==digest,"file "+name)
    frozen = json.loads((out/"freeze.json").read_bytes())
    require(pin(Path(__file__).with_name("lake.py"))==frozen["input"]["code"],"lake code")
    require(pin(Path(__file__).with_name("LAKE.md"))==frozen["input"]["plan"],"lake protocol")
    with np.load(out/"grid.npz",allow_pickle=False) as g:
        grid = pd.DataFrame({key:g[key] for key in g.files})
    with np.load(out/"predictions.npz",allow_pickle=False) as p:
        predictions = pd.DataFrame({key:p[key] for key in p.files})
    require(len(predictions.columns)==51 and len(predictions)==len(grid),"incomplete predictions")
    actions = pd.read_csv(out/"decisions.csv")
    require(len(actions)==grid.profile.nunique(),"decision count")
    visits = pd.factorize(grid.profile,sort=False)[0]
    for key in actions:
        choices = actions[key].to_numpy()[visits]
        require(np.isin(choices,[1,3,5]).all(),"invalid action")
        for m in ("Direct","Residual","Hybrid","Ridge","ExtraTrees","Copy"):
            pred = predictions[key+"_"+m].to_numpy()
            for d in [1,3,5]:
                keep = choices==d
                np.testing.assert_array_equal(pred[keep],predictions[f"Fixed{d}_{m}"][keep])
    packed = "all13k_profiles_packed.pt"
    y = references(raw/packed,grid,frozen["input"]["source"][packed])
    losses = predictions.sub(y,axis=0).pow(2)
    saved = pd.read_csv(out/"summary.csv").set_index(["subset","method"])
    stored = pd.read_csv(out/"entities.csv")
    external = []
    for subset,keep in (("all",grid.z>6),("below10",grid.z>10),("new_weather",grid.novel)):
        errors = reduce_errors(grid[keep],losses[keep])
        prior = stored[stored.subset==subset]
        np.testing.assert_allclose(errors.to_numpy(),prior[errors.columns].to_numpy(),atol=1e-10,rtol=1e-10)
        for method in errors:
            e = np.sqrt(errors[method].mean())
            np.testing.assert_allclose(e,saved.loc[(subset,method),"rmse_C"],atol=1e-10,rtol=1e-10)
        components = prior.weather_component.to_numpy()
        cells = grid.loc[keep,["entity","cell"]].drop_duplicates().copy()
        cells["component"] = cells.entity.map(dict(zip(errors.index,components)))
        require(cells.groupby("cell").component.nunique().max()==1,"split weather cells")
        external.extend(contrasts(subset,errors,components))
    stream = StringIO()
    writer = csv.DictWriter(stream,fieldnames=external[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(external)
    checked(out/"matched_trees.csv",stream.getvalue().encode())
    info = dict(stage="post-hoc independent reduction", archive=pin(raw/packed),
                seal=pin(out/"seal.json"), audit=pin(out/"audit.json"),
                code=pin(Path(__file__)), matched=pin(out/"matched_trees.csv"),
                intervals="pointwise paired 10000 resamples", seed=20621,
                checked_rows=len(saved), models=len(predictions.columns))
    checked(out/"verify.json",(json.dumps(info,sort_keys=True,indent=2)+"\n").encode())
    print("Verified",len(saved),"conditional lake results and",len(external),"matched contrasts")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    verify(args.raw,args.out)
