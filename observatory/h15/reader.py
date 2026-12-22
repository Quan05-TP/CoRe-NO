"""Common reader factory for the head-to-head experiment.
Fixed geometry, no labels from the reference system. All models accept
a normalized [N,75] matrix. All-Scalar tasks retain every reading.
"""
from . import coherence,orbit,panels,pack,readers,innovation,spectra
from . import reconstruct,fields,multi,operator as op
import torch,numpy as np

def group(name):
    if name in ("PlateFast","Thermal1Now","Thermal2Now","Plates0","DeckSlow","TongueNow",
                  "WClose","WSix","UClose","Drift","Joint"):return 4
    return 8

def geometry(name):
    p=pack.layout(name)
    if np.any(p[:,3]):raise ValueError("primary comparisons use scalar channels")
    return p[:,:3]

def make(name,kind,data,depth=4,width=192):
    p=geometry(name)
    k=group(name)
    if kind.startswith("Dispatch."):
        from . import dispatch
        return dispatch.Dispatch(p,data["fit"],k,kind[9:],width,depth)
    if kind.startswith("Retarded."):
        from . import retarded
        return retarded.Retarded(p,retarded.joint(data["fit"]),k,kind[9:],width,depth)
    if kind=="Lattice":return fields.Lattice(p,h=160)
    if kind.startswith("Orbit"):
        if kind=="Orbit8":return orbit.Orbit(p,"Eight",h=224)
        if kind=="Orbit4":return orbit.Orbit(p,"Thermal",h=224)
        return orbit.Orbit(p,"Eight" if k==8 else "Thermal",h=224)
    if kind.startswith("Co."):
        return coherence.Coherence(p,innovation.products(data["fit"]),kind[3:],k,width,depth)
    if kind.startswith("Innov."):
        return innovation.Innovation(p,innovation.products(data["fit"]),kind[6:],width,k)
    if kind.startswith("Bridge."):
        return reconstruct.Bridge(pack.layout(name),innovation.products(data["fit"]),k,kind[7:],width)
    if kind.startswith("Spectra"):
        return spectra.Advance(p,"Spectra"if k==8 else"Thermal")
    if kind.startswith("Synthesis."):
        from . import synthesis
        return synthesis.Synthesis(p,innovation.products(data["fit"]),k,kind[10:],width,depth)
    return readers.Competitor(kind,p)

def parameters(m):return sum(v.numel()for v in m.parameters()if v.requires_grad)
