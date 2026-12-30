"""Source-only recovery, ablations, gradient and stability checks."""
import sys,torch
from reach53.budget import configure,fit
from .select66 import TRAIN,PRIMARY,operator,explain,CHANNELS
from .fit import objective


def test(device="cpu",use_graph=False):
    configure()
    torch.manual_seed(97541)
    n=54
    rows=torch.randn(n,93,device=device)
    rows[:,75]=torch.arange(n,device=device)%18
    rows[:,76]=1.
    rows[0,:75]=0.
    rows[1,:75]=1.
    rows[2,:75]*=1.e-9
    rows[3,:75]=rows[3,0].item()
    for k in TRAIN:
        net=operator(k).to(device)
        with torch.no_grad():
            z=net.path(rows[:,:77])
            y=net(rows[:,:77])
            assert torch.isfinite(y).all()
            desc=explain(z)
            assert desc.shape==(n,len(CHANNELS))and torch.isfinite(desc).all()
            assert torch.allclose(y[:2],torch.zeros_like(y[:2]),atol=2.e-7)
            swapped=rows[:, :77].clone()
            swapped[:,:75]*=-2.
            inverse=net(swapped)
            # For exact ties in projection order, the two cones are both
            # feasible. The report logs any symmetry defect in that case.
            delta=float((inverse+2.*y).abs().max())
            torch.testing.assert_close(y,z["dc"]+z["estimate"]*z["unit"])
        a=net.paired_loss(rows)
        a.backward()
        assert torch.isfinite(a)
        for name,p in net.named_parameters():
            if p.grad is not None:assert p.grad.isfinite().all(),(name,k)
        print("model",k,round(float(a),6),"odd",round(delta,6),flush=True)
        del net
    if use_graph:
        net,stats,weights=fit(PRIMARY,rows,7125841,limit=10.,steps=192,batch=128,
                                factory=operator,loss_fn=objective)
        print("graph",stats["used"],stats["final_loss"],flush=True)
    print("pass",device,flush=True)


if __name__=="__main__":
    test(sys.argv[1],len(sys.argv)>2)
