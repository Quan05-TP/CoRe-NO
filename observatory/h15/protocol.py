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
        "Bridge.Real","Spectra","Synthesis.Empty","Synthesis.Flat",
        "Lattice","MLP","DeepONet","SHRED","AdaptiveLinear","FNO","UNet","Attention","Set")
ANALYTIC=("Hold","Trace","TraceJ0","GP","Ridge","Support","Nystrom","Neighbors","Adaptive")
CLOSED=tuple(s for s in ANALYTIC if s!="Support")+("SupportRidge","SupportKRR","SupportAKR")
STRICT=(PRIMARY,"Co.Raw","Orbit","SHRED","FNO","DeepONet","MLP","Lattice")
ACQUISITION=("FourComb","Thermal1Now","PlateFast","WSix","Drift","Joint")
CAP=104.
TRANSFER_CAP=68.
SOURCE_ONLY="common"
CAL_MAX=20.
RATE=.00135
PILOT=16
HOLDOUT="285e549b3602bf034821ef119d25305ef6dd5dabfcd58b98fee10eb0561d730b"

def design(root,key):
    manifest=root/"query.json"
    raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HOLDOUT:raise ValueError("holdout manifest")
    source=json.loads(raw)
    f=root/"blind"/(key+".npz")
    receipt=source["pilot"] if key=="pilot" else source["queries"][key]["sha"]
    if hashlib.sha256(f.read_bytes()).hexdigest()!=receipt:raise ValueError("input checksum")
    with np.load(f)as d:
        if d.files!=["x"]:raise ValueError("input fields")
        x=d["x"]
    if x.shape!=(673,PILOT if key=="pilot"else 75)or not np.isfinite(x).all():
        raise ValueError("input shape")
    if key!="pilot":
        a=hashlib.sha256(pack.layout(key).astype("<i8").tobytes()).hexdigest()
        if source["queries"][key]["layout"]!=a:raise ValueError("layout checksum")
    return x
