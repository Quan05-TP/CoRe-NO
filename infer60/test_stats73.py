"""Reselecting a winner within a draw must be at least as competitive as any fixed rival."""
import numpy as np
from . import stats73 as s


def raw(rng):
    u=len(s.ACTIONS)
    k=len(s.READERS)
    z=rng.uniform(.5,1.2,(8,4,k,u,2))
    den=rng.random((4,2))+1.
    den=np.repeat(den[None],8,axis=0)
    prob=rng.multinomial(80,np.ones(6)/6,(8,4))
    static=np.take(z[:,:,0],s.FIXED,axis=2)
    choose=np.einsum("ijkl,ik->ijl",static,prob.sum(1)/320.)
    local=np.einsum("ijkl,ijk->ijl",static,prob/80.)
    decision=np.concatenate((z[:,:,0],np.stack((static.mean(2),choose,local,static.min(2)),2)),2)
    return dict(grid=z,target=den,frequency=prob,decision=decision,fixed=static)


def main():
    rng=np.random.default_rng(42222)
    seeds,blocks=s.draws(17)
    db=[raw(rng)for _ in s.RECORDS]
    for v in s.METHODS:
        a=s.evaluate(db,v,dict(),seeds,blocks,"cpu")
        results={(d["panel"],d["reference"]):d for d in a["effects"]}
        for panel in s.PANEL:
            for name in ("gain","low","high"):
                x=results[panel,"Envelope"][name]
                assert x<=results[panel,"Paired"][name]+1.e-11
                assert x<=results[panel,"Single"][name]+1.e-11
        print("checked",v,len(a["effects"]),len(a["ranks"]),flush=True)


if __name__=="__main__":main()
