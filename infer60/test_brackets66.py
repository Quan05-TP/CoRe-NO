"""Check exact finite order and numerical equivalence on synthetic data only."""
import sys,numpy as np
import torch
from reach53.aperture import GAPS,design
from reach53.horizon_forecast import kernels
from reach53.budget import configure
from .brackets66 import positions,QUERY,Order,Kernel,R,exclusion,scan


def test(device="cpu"):
    configure()
    rng=np.random.default_rng(657641)
    err=[]
    maximum_gap=[]
    packed=Kernel().to(device)
    models={n:Order(n).to(device)for n in (27,75)}
    for n,op in models.items():
        for j,g in enumerate(GAPS):
            for a,layout in enumerate(design(g)[:1]if n==27 else design(g)):
                code=j if n==27 else j*6+a
                plan=layout[:n]
                d=positions(plan)
                q=positions(QUERY)
                def tensor(v):
                    return torch.as_tensor(v,device=device,dtype=torch.float32)
                rows=torch.arange(R,device=device)
                codev=torch.full_like(rows,code)
                # Every ordered row uses a different translating front. Include
                # large amplitudes, very distinct sharpness and either sign.
                sign=rng.choice([-1.,1.],(R,1))
                t=rng.uniform(-4,4,(R,1))
                w=np.exp(rng.uniform(-1.5,2,(R,1)))
                f=lambda h:sign*np.tanh((h+t)/w)
                clean=f(d)
                hidden=tensor(np.diff(f(q).reshape(R,2,16),axis=1)[:,0])
                hidden-=hidden.mean(1,True)
                reading=tensor(clean)
                data=op(reading,codev)
                assert data["eps"][rows,rows].max()<1.e-6
                flip=op(-reading,codev)
                for key in ("center","linear"):
                    torch.testing.assert_close(flip[key],-data[key],rtol=1.e-5,atol=1.e-6)
                bound=data["bound"][rows,rows]
                diff=data["center"][rows,rows]-hidden
                excess=diff.square().mean(-1).sqrt()-bound
                assert excess.max()<3.e-6
                maximum_gap.append(float(bound.max()))
                # Account for fixed observational errors as well. The original
                # clean response need not belong to the minimum tolerance set.
                noise=tensor(rng.uniform(-.06,.06,reading.shape))
                z=(reading+noise)*tensor(sign)
                sorted_z=z.gather(1,tensor(d.argsort(1)).long())
                ref=torch.triu(sorted_z[:,:,None]-sorted_z[:,None]).amax((1,2))*.5
                torch.testing.assert_close(ref,exclusion(sorted_z))
                assert ref.max()<=.060001
                lower=sorted_z.cummax(-1).values-.06
                upper=sorted_z.flip(1).cummin(-1).values.flip(1)+.06
                r=op.right[code]
                l=lower.gather(1,r-1)
                u=upper.gather(1,r)
                true=tensor(f(q)*sign)
                assert (true-l).min()>=-2.e-6 and (u-true).min()>=-2.e-6
                # Compare the packed derivative computation with the original
                # combined leave-station-out criterion at the same layout.
                if n==75:
                    v=rng.normal(size=(32,n)).astype("f")
                    b=torch.full((len(v),),code,device=device,dtype=torch.long)
                    raw=kernels(v.astype("d"),plan)["AKR"]
                    new=packed(tensor(v),b)[0].cpu().numpy()
                    err.append(float(np.max(np.abs(raw-new))))
                    np.testing.assert_allclose(raw,new,rtol=4.e-4,atol=2.e-5)
                # Flat response under constant measurements.
                flat=op(torch.ones_like(reading[:1]),codev[:1])
                assert not flat["center"].any()and not flat["linear"].any()
    print("finite orders",len(maximum_gap)*R,"largest bound",max(maximum_gap),
          "max AKR difference",max(err),flush=True)


if __name__=="__main__":test(*sys.argv[1:])
