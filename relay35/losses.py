"""Common per-window objective. Never impose pair labels on iid blocks."""
import torch
from relay34.continuation import phase


def rms(x,eps=1.e-10):
    return x.square().mean(-1,keepdim=True).clamp_min(eps).sqrt()


def labels(q):
    # Signed gain predicted at several strengths. The direction is
    # fixed, so loss along this ray is a convex function per outcome.
    y,v,unit,ladder=q
    yd=y[:,None]
    z=v[:,None]*ladder[:, :,None]
    r=rms(yd,1.e-12)
    dist=rms(yd-z,1.e-12)
    # Lipschitz in Euclidean distance. Division by prediction norm
    # bounds the label on every window, independent of its units.
    amp=rms(v,1.e-12)
    value=(r-dist).squeeze(-1)/amp
    return value.clamp(-1.5,1.),(dist<r).squeeze(-1).float()


def fit_loss(out,target,aux,net):
    core=net.core
    y=target.index_select(1,core)
    p=out.index_select(1,core)
    diff=p-y
    ref=rms(target,.00001)
    d=aux[0].clamp_min(.03)
    scale=.45+.55/d
    basic=rms(diff,.000015)+.30*rms(out-target,.00005)
    # The primary score is a spatial RMSE of one future increment.
    # Impose no fictitious labels between neighboring rows.
    obj=(scale*basic).mean()
    if net.angle:
        a=phase(out)
        b=phase(target)
        h=(a*b).mean(1,keepdim=True)
        v=(rms(a,1.e-13).square()+(.03*ref.square()).square()).sqrt()
        obj=obj+.068*((1.-h/v/rms(b,1.e-13))*ref*scale).mean()
    if net.probe:
        conf,v=aux[1:]
        advantage,success=labels((y,p.detach(),d,net.ladder))
        obj=obj+.07*(v-advantage).square().mean()
        obj=obj+.035*torch.nn.functional.binary_cross_entropy_with_logits(conf,success)
    return obj
