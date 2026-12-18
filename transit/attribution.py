"""Post-seal diagnosis, without selecting a new predictor or rescaling it."""
from pathlib import Path
import sys
import numpy as np
from . import score,infer


def components(truth,base,estimate):
    """Normalized risk improvement from a correction with its exact two terms.

    The best positive rescaling uses labels, for diagnosis only. Global inner
    products pool trajectories and seeds. No test-set coefficients are deployed.
    """
    denom=np.mean(truth**2)
    if not denom>0.:
        raise ValueError("zero motion on entire stratum")
    update=estimate-base
    residual=truth-base
    linear=np.mean(residual*update)/denom
    norm=np.mean(update**2)/denom
    left=np.mean(residual**2)/denom
    right=np.mean((estimate-truth)**2)/denom
    if abs((left-right)-(2.*linear-norm))>1.e-9*max(left,right,1.):
        raise ValueError("identity")
    return dict(reference_skill=1.-left,skill=1.-right,incremental_skill=2.*linear-norm,
                twice_alignment=2.*linear,correction_energy=norm,
                residual_cosine=linear/np.sqrt(left*norm) if left*norm>0 else None,
                label_oracle_gain=max(0.,linear)**2/norm if norm else 0.)


def run(b,out,pin):
    if score.seal(b)!=pin:
        raise ValueError("seal mismatch")
    rows=[]
    for t in infer.TASKS:
        data,_=score.read(b,t)
        _,y,_=score.truth(b,t)
        for area,mask in (("center",score.DEPTH>=3),("edge",score.DEPTH<2)):
            delta=lambda z:(z[...,1,:]-z[...,0,:])[...,mask]
            target=delta(y)
            ranks=np.argsort(-np.mean(target**2,axis=-1),kind="stable")
            for name,indices in (("all",ranks),("top_quarter",ranks[:16])):
                for a in infer.PRIMARY+("PhaseDrift","DriftFlat","DriftReverse"):
                    bases=["Hold"]
                    if a in infer.PRIMARY:
                        bases+=score.controls(a)["prior"]+[a[:-4]+"FixBlind",a[:-4]+"FixReverse"]
                    else:
                        bases+=["SpectralProbe"]
                    for ref in bases:
                        v=components(target[indices],delta(data[ref])[:,indices],delta(data[a])[:,indices])
                        rows.append(dict(task=t,area=area,stratum=name,count=len(indices),arm=a,base=ref,**v))
    score.table(out,rows)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
