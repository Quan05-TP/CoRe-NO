"""Diagnostics of propagation in field coordinates, independent of latent basis.

A ray goes from one edge of the masked stripe to the midpoint. Opposing
rays never share a cell. Report coherent and transversely varying parts.
Quadrature uses the two signed differences directly. All energies and
cross powers are accumulated before ratios are taken. No phase assigned
to a zero-amplitude path.
"""
import numpy as np
from . import geometry as g
R=g.R
BANDS=("all","mean","residual")
DEPTH=5
# Unintegrated summaries for paired tests of the depth 4-5 mechanism.
KEEP=tuple("Response."+k for k in ("Inward","Stationary","NoPhase","NoScale",
                                     "Independent","Wrong","Direct"))
FIELDS=("truth","pred","error","cross","last_truth","last_pred","last_error",
        "last_cross","q_truth","q_pred","q_error","q_real","q_imag",
        "path_real","path_imag","path_mass","path_nonzero","q_mass",
        "dc_truth","dc_pred","dc_error","ny_truth","ny_pred","ny_error")
INDEX={v:j for j,v in enumerate(FIELDS)}
COMPACT=("q_real","q_pred","q_truth","path_real","path_mass","last_truth","last_error")


def rays(y):
    z=np.asarray(y,dtype=np.float64).reshape(-1,4,4,10)
    return np.stack((z[...,:5],z[...,9:4:-1]),-2).transpose(0,1,4,3,2)


def split(z):
    v=z.mean(-1,keepdims=True)
    return z,np.broadcast_to(v,z.shape),z-v


def wave(z):
    return (z[:,0]-z[:,2])+1j*(z[:,1]-z[:,3])


def moments(y,p):
    # [rows,5 depths,2 sides,4 transverse sites] per quadrature
    a,b=wave(y),wave(p)
    c=a.conj()*b
    # b_d b_1* (a_d a_1*)* = c_d c_1*
    h=c*c[:,:1].conj()
    def real(z):
        return z.mean((-1,-2))
    def q(z):
        return real(z.real**2+z.imag**2)
    def levels(u,v):
        return [real(w)for w in (u*u,v*v,(u-v)**2,u*v)]
    def temporal(u,v):
        return [f.mean(1)for f in levels(u,v)]
    dc=lambda x:x.mean(1)
    ny=lambda x:.25*(x[:,0]-x[:,1]+x[:,2]-x[:,3])
    m=np.stack([*temporal(y,p),*levels(y[:,-1],p[:,-1]),
                q(a),q(b),q(a-b),real(c.real),real(c.imag),
                real(h.real),real(h.imag),real(np.abs(h)),real(h!=0),real(np.abs(c)),
                *levels(dc(y),dc(p))[:3],*levels(ny(y),ny(p))[:3]],-1)
    assert m.shape==(len(p),DEPTH,len(FIELDS))
    return m


def stats(v):
    a=dict(zip(FIELDS,v))
    val=g.ratio
    k=(a["q_pred"]*a["q_truth"])**.5
    return dict(**a,alignment=val(a["q_real"],k),imag=val(a["q_imag"],k),
          coherence=val(np.hypot(a["q_real"],a["q_imag"]),k),
          cosine=val(a["q_real"],a["q_mass"]),
          phase=val(a["path_real"],a["path_mass"]),
          rotation=val(a["path_imag"],a["path_mass"]),
          gain=val(a["cross"],a["truth"]),last_gain=val(a["last_cross"],a["last_truth"]),
          relative_power=val(a["pred"],a["truth"]),
          skill=g.points(a["error"],a["truth"]),
          last_skill=g.points(a["last_error"],a["last_truth"]),
          q_skill=g.points(a["q_error"],a["q_truth"]),
          dc_skill=g.points(a["dc_error"],a["dc_truth"]),
          ny_skill=g.points(a["ny_error"],a["ny_truth"]))


class Paths:
    def __init__(self,y):
        self.y=split(rays(y))
        assert y.shape==(g.LOOK,160)
        self.report={}
        self.deep=np.full((g.NS,len(KEEP),len(BANDS),g.LOOK,len(COMPACT)),np.nan)

    def add(self,index,arm,pair,choice):
        assert arm in g.PROFILES
        a,b=pair
        # At a selected row each moment is exactly a potential moment.
        # Positive scalar correction multiplies the prediction at all
        # depths and times. Recompute even for a zero scalar.
        for version in R.VERSIONS:
            for band,j in zip(BANDS,range(3)):
                def evaluate(z):
                    p=z["strip"]
                    if version=="adjusted":
                        p=p*z["factor"][:g.LOOK,None]
                    return moments(self.y[j],split(rays(p))[j])
                left,right=evaluate(a),evaluate(b)
                for k,policy in enumerate(g.POLICY):
                    m=g.by_policy(choice,k,left,right)
                    if k==0 and version=="raw"and arm in KEEP:
                        v=m[:,3:].mean(1)
                        self.deep[index,KEEP.index(arm),j]=v[:,[INDEX[h]for h in COMPACT]]
                    # Check the full-strip temporal Parseval identity.
                    if j==0:
                        rhs=m[:,:,INDEX["dc_error"]]+m[:,:,INDEX["ny_error"]]+.125*m[:,:,INDEX["q_error"]]
                        assert np.allclose(rhs,m[:,:,INDEX["error"]],rtol=1.e-9,atol=1.e-18)
                    for panel,sl in R.CUT.items():
                        key=arm,version,policy,panel,band
                        if index==0:
                            assert key not in self.report
                            self.report[key]=np.zeros((DEPTH,len(FIELDS)))
                        self.report[key]+=m[sl].mean(0)/g.NS

    def finish(self,folder,tag):
        assert len(self.report)==len(g.PROFILES)*2*3*7*len(BANDS)
        rows=[]
        for (arm,v,policy,panel,band),m in self.report.items():
            # Depth 4-5 samples are exactly the central 4x4 cells.
            for region,x in [(str(i+1),a)for i,a in enumerate(m)]+[
                    ("edge",m[:3].mean(0)),("deep",m[3:].mean(0))]:
                rows.append(dict(budget=tag,policy=policy,reader=arm+"."+v,
                                 panel=panel,band=band,depth=region,**stats(x)))
        g.array(folder/"spectra.npy",self.deep)
        g.table(folder/"paths.csv",rows)
        return ["spectra.npy","paths.csv"]
