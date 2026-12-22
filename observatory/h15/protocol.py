"""Centralized definitions for the blinded head-to-head. See PROTOCOL.md."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from . import pack

PLANS=("FourComb","Thermal1Now")
SEEDS=(7841,10007,12659,18121,24179,31321,43613,58243)
# Single source mixture for both test systems. These archive pairs are the
# intersection at the two acquisition plans, with all outcomes hidden.
VIEW="common"
BATCH=384
FIXED=2048
PRIMARY="Synthesis.Joint"
NEURAL=(PRIMARY,"Co.Causal","Co.Raw","Orbit","Innov.Reverse","Co.Solo",
        "Synthesis.Uniform","Retarded.Resolved","Retarded.NoBand","Retarded.NoOdd",
        "Dispatch.Soft","Dispatch.NoLaw","Dispatch.Uniform",
        "Bridge.Real","Spectra","Synthesis.Empty","Synthesis.Flat",
        "Lattice","MLP","DeepONet","SHRED","AdaptiveLinear","FNO","UNet","Attention","Set")
ANALYTIC=("Hold","Trace","TraceJ0","GP","Ridge","Support","Nystrom","Neighbors","Adaptive","FullAKR")
CLOSED=tuple(s for s in ANALYTIC if s!="Support")+("SupportRidge","SupportKRR","SupportAKR")
STRICT=(PRIMARY,"Co.Raw","Orbit","SHRED","FNO","DeepONet","MLP","Lattice",
        "Synthesis.Uniform","Retarded.Resolved","Dispatch.Soft")
STANDARD=("MLP","DeepONet","SHRED","AdaptiveLinear","FNO","UNet","Attention","Set")
REPLAY=(PRIMARY,"Synthesis.Uniform","Retarded.Resolved","Dispatch.Soft","Co.Raw",
        "Co.Causal","Orbit","FNO","DeepONet","SHRED","MLP","UNet")
ACQUISITION=("FourComb","Thermal1Now","PlateFast","WSix","Drift","Joint")
CAP=104.
TRANSFER_CAP=68.
SOURCE_ONLY="common"
CAL_MAX=20.
RATE=.00135
PILOT=16
HOLDOUT="285e549b3602bf034821ef119d25305ef6dd5dabfcd58b98fee10eb0561d730b"

STRESS="d0edbe703753d54464da32a42e6162b3f61922412bc97464556169e8c6ed190e"
WINDOWS="ca3863ef8e5be6d3d82ba0eccef5a9b6057e202b072805c2c32e30e79ec45ac5"
def design(root,key,stress=False):
    manifest=(root/"stress"/"manifest.json" if stress else root/"query.json")
    if not manifest.exists() and not stress:manifest=root/"curator"/"holdout.json"
    raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=(STRESS if stress else HOLDOUT):raise ValueError("holdout manifest")
    source=json.loads(raw)
    f=root/("stress" if stress else "blind")/(key+".npz")
    receipt=source["pilot"] if key=="pilot" else source["queries"][key]["sha"]
    if hashlib.sha256(f.read_bytes()).hexdigest()!=receipt:raise ValueError("input checksum")
    with np.load(f)as d:
        if d.files!=["x"]:raise ValueError("input fields")
        x=d["x"]
    if x.shape!=(96 if stress else 673,PILOT if key=="pilot"else 75)or not np.isfinite(x).all():
        raise ValueError("input shape")
    if key!="pilot":
        a=hashlib.sha256(pack.layout(key).astype("<i8").tobytes()).hexdigest()
        if source["queries"][key]["layout"]!=a:raise ValueError("layout checksum")
    return x
