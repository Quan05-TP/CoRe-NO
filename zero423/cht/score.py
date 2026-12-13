"""Sealed CH scoring. Run only after the complete training protocol is frozen."""
from pathlib import Path
import hashlib
import json
import numpy as np


def diagnostic(base, view_name, pred):
    """Score physical-unit predictions in original sample and row-major query order."""
    base=Path(base)
    name=Path(view_name).stem
    if name not in ("test","test_pre","test_2x","test_4x"):
        raise ValueError(f"Unknown CH test view {name}")
    meta=json.loads((base/"provenance.json").read_text("utf8"))
    diag=base/"test_transport.npz"
    if hashlib.sha256(diag.read_bytes()).hexdigest()!=meta["test_transport_sha256"]:
        raise ValueError("CH thermal audit checksum mismatch")
    with np.load(base/(name+".npz"),allow_pickle=False) as target:
        y=target["y"].astype(float)
        groups=target["group"].astype(str)
        solid=target["x"][...,-1]
    if hasattr(pred,"detach"):
        pred=pred.detach().float().cpu().numpy()
    pred=np.asarray(pred,dtype=float)
    if y.shape!=pred.shape or not np.isfinite(pred).all() or len(y)%2:
        raise ValueError("Expected complete CH predictions [N,Q,1] in physical units")
    if not np.array_equal(groups[::2],groups[1::2]) or len(np.unique(groups))!=len(groups)//2:
        raise ValueError("Mismatched control pairs")
    if name=="test_pre" and not np.array_equal(solid[::2],solid[1::2]):
        raise ValueError("Intervention comparison exposed a post-treatment reading")
    with np.load(diag,allow_pickle=False) as f:
        if not np.array_equal(groups,f["group"]):
            raise ValueError("Mismatched CH flux rows")
        flux=f["integrated_flux"].astype(float)
        u0=f["initial_profile"].astype(float)
        has_refined="refined_coarse" in f and name=="test"
        if has_refined:
            refine=f["refined_coarse"]
            rid=f["refinement_case_rows"].ravel()
    n=int(round((y.shape[1]/2)**.5))
    step=u0.shape[1]//n
    if step<1 or 2*n*n!=y.shape[1] or step*n!=u0.shape[1]:
        raise ValueError("Grid not nested")
    before=u0.reshape(len(y),n,step).mean(-1)
    # Depth-integrated heat change in each slab plus net horizontal-mean
    # vertical transport from independent time integration of the FV flux.
    def closure(a):
        after=a.reshape(len(a),n,2*n).mean(-1)
        return (after-before)/n+np.diff(flux[:,::step],axis=1)
    def rms(a):
        return float(np.sqrt(np.mean(np.square(a))))
    error=pred-y
    response=y[::2]-y[1::2]
    diff=error[::2]-error[1::2]
    result={"view":name,"pre_only":name=="test_pre","height":n,
            "reference_slab_heat_rms":rms(closure(y)),
            "predicted_slab_heat_rms":rms(closure(pred)),
            "sensor_response_pair_rms":rms(solid[::2]-solid[1::2]),
            "paired_field_signal_rms":rms(response),
            "paired_response_error_rms":rms(diff),
            "paired_error_mse_by_family":(diff**2).mean(axis=(1,2)).tolist()}
    if has_refined:
        result.update(refined_coarse_rmse=rms(refine-y[rid]),refined_pair_count=len(rid)//2)
    for label in ("id","ood"):
        idx=np.char.startswith(groups[::2],"test-"+label+"-")
        if idx.any():
            result[label]={"families":int(idx.sum()),"field_rmse":rms(error[np.repeat(idx,2)]),
                           "response_rmse":rms(diff[idx]),"response_signal_rms":rms(response[idx])}
    return result
