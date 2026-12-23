"""Check agreement of internal forecasts with measurable or latent evidence."""
import numpy as np
import torch


def correlation(x,y):
    a,b=(v.ravel().astype("f8")for v in (x,y))
    a=a-a.mean()
    b=b-b.mean()
    return float(a@b/max(float(np.linalg.norm(a)*np.linalg.norm(b)),1.e-25))


def comparison(q,w,u,y,obs):
    """Uncertainty for a query independent of amplitude of the readings.

    q [cases,paths,16], w [cases,paths], u,y [cases,16], obs [cases,75].
    All predictions are restored to field units before aggregation.
    """
    def size(a):return np.sqrt(np.mean(a*a,axis=-1))
    def avg(x):return float(x.mean())
    mean=(q*w[...,None]).sum(1)
    around=size(q-mean[:,None])
    spread=np.sqrt((around**2*w).sum(1))
    scale=np.maximum(size(obs-obs.mean(1,keepdims=True)),1.e-8)
    err=size(u-y)
    signal=size(u)
    ref=size(y)
    gain=ref-err
    zero=(spread==0.)
    low=signal/(spread+.003*scale)
    energy=(size(q-y[:,None])*w).sum(1)
    term=(size(q[:,:,None]-q[:,None])*w[:,:,None]*w[:,None]).sum((1,2))
    out=dict(futures=avg(energy),energy=avg(energy-.5*term),diversity=avg(spread),
        error=avg(err),mixture=avg(size(mean-y)),hold=avg(ref),
        hit_rate=avg(gain>0.),degenerate=avg(zero),top=avg(w.max(1)),sample_oracle=avg(size(q-y[:,None]).min(1)),
        spread_error=correlation(err,spread),
        normalized_spread_error=correlation(err/scale,spread/scale),
        signal_error=correlation(err/scale,signal/scale),
        separation=correlation(low,gain>0.),signal_separation=correlation(signal/scale,gain>0.))
    # Select 50% by rank, then assess everybody, even those assigned zero.
    for tag,score in (("policy",low),("amplitude",signal/scale),("spread",-spread/scale)):
        picked=score.argsort(kind="stable")[len(score)//2:]
        out[tag+"_precision"]=avg(gain[picked]>0.)
        out[tag+"_gain"]=float(100.*gain[picked].sum()/max(1.e-30,ref.sum()))
    return out


def explore(model,x,y):
    from ..h15.source import norm,rms
    with torch.no_grad():
        z,s=norm(x)
        p=model(z)*s
        if model.__class__.__name__=="Ray":
            _,r,d=model.decode(*model.encode(z),len(z),True)
            model.action="off"
            try:b=model(z)*s
            finally:model.action=None
            a=rms(r)*s
            q=rms(d)*s
            err=rms(y-p)-rms(y-b)
            return dict(pre=float(a.mean()),post=float(q.mean()),violations=int((q>a*1.0002+1.e-6).sum()),
                        wrong=float(((a>q)&(err>0)).float().mean()),difference=float(err.mean()),
                        mean_correlation=correlation((a-q).cpu().numpy(),-err.cpu().numpy()))
        paths,w=model.observed(z)
        def cpu(t):return t.cpu().numpy().astype("f8")
        result=comparison(*map(cpu,(paths*s[:,None],w,p,y,x)))
        if hasattr(model,"support"):
            result.update(empirical(cpu(p),cpu(y),cpu(model.support(z)*s.square())))
        return result


def empirical(a,y,margin):
    gain=(a*(2.*y-a)).mean(-1)
    bound=margin.reshape(gain.shape)
    base=max(1.e-20,float((y*y).mean()))
    return dict(hull_mean=float(bound.mean()/base),hull_actual=float(gain.mean()/base),
                hull_miss=float((gain<bound-1.e-8*base).mean()),
                hull_active=float((bound>1.e-8*base).mean()),
                hull_negative=float((bound< -1.e-8*base).mean()),
                hull_rank=correlation(gain,bound))
