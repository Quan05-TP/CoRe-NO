"""Post-purchase correction. No global target statistics or target IDs."""
import torch
from .passage import P,A,D,estimate,centered,norm,projection,states,tt,GAP

NEW=("Boundary","NoCheck","InnerOnly","SoftMedian","OneLaw","Posterior",
     "AffineCov","Tempered","Strict","Assign")
FIELDS=("eligible","constant","compatibility","overlap","predicted_rms",
        "within","between","concentration","distance","change","covered_radius",
        "strict","before","after","genie")
APPRAISAL=("MinUpper","Genie","WithinPlan","Diversity")


def consistency(x,first,last):
    # Under a fixed correct scaled Gaussian, q_p and q_f-q_p are
    # independent scaled chi-squares. The guards are descriptive checks,
    # not a calibrated F test on a selected model or under misspecification.
    evidence,scale,_,_=first.infer(x[:,:P+1])
    posterior,large,_,_=last.infer(x)
    pilot=scale*(P-2)
    full=large*(D-2)
    innovation=(full-pilot).clamp_min(0.)
    ratio=(innovation/A)/(pilot/P)
    compatible=(ratio>=.25)&(ratio<=4.)
    support=(compatible*evidence).sum(1)
    overlap=(evidence*posterior).sqrt().sum(1)
    flat=(x[:,:P+1].amax(1)==x[:,:P+1].amin(1))
    return (~flat)&(support>=.5)&(overlap>=.1),flat,support,overlap


def correct(x,base,first,last):
    assert x.ndim==2 and x.size(1)==75 and base.shape==(len(x),16)
    r=estimate(x,first,last)
    valid,flat,support,overlap=consistency(x,first,last)
    q=centered(base.double())
    dc=base.double().mean(-1,True)
    u=r["spatial"]
    sigma=r["scale"].sqrt()
    separation=norm(q-u)
    def choose(z,okay=valid):
        return torch.where(okay[:,None],z,q)
    # Projection recovers the source predictor when it lies inside the ball.
    # It does not increase centered distance when the target lies there.
    ball=projection(q,u,sigma)
    principal=choose(ball)
    p,s,m,_=last.infer(x)
    lower=(p*norm(q[:,None]-centered(m))).sum(1)
    strict=(lower>r["upper"])&valid
    variants=(principal,ball,choose(projection(q,u,r["within"].sqrt())),
              r["center"],centered(r["mode"]),u,centered(r["linear"]),
              centered(r["warm"]),choose(r["center"],strict),choose(u))
    out=torch.stack(variants,1)+dc[:,None]
    # Exactly preserve the source on abstention, even after casting to fp32.
    out=out.to(base.dtype)
    out[:,0]=torch.where((valid&(separation>sigma))[:,None],out[:,0],base)
    stats=torch.stack((valid,flat,support,overlap,sigma,r["within"],r["between"],
        r["concentration"],separation,norm(principal-q),separation<=sigma,strict,
        r["before"],r["after"],r["best"]),1)
    assert out.shape==(len(x),len(NEW),16) and stats.size(1)==len(FIELDS)
    return out,stats
