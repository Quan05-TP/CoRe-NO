"""Checks on synthetic inputs. No study, calibration or reserve files used."""
from pathlib import Path
import numpy as np
import torch
from . import execute as U, forecast as W, sibling as S, harmonic as V

T,P,I,H=U.T,U.P,U.I,U.H


def ordering():
    P.check()
    for s in range(8):
        assert P.jobs(s,T.NAMES)==T.jobs(s)
    np.testing.assert_array_equal(np.r_[W.X.ORDER, np.arange(W.Q.PUBLIC,W.Q.TOTAL)][
        W.Q.order()][W.order()],np.arange(W.Q.TOTAL))
    # The temporal, fast and side coordinates are checked directly.
    a=V.windows().numpy()
    y=np.random.default_rng(172).normal(size=(2,4,4,10))
    d=(y.reshape(2,160)@a.T).reshape(2,5,4,2,4)
    u=np.stack([y[...,:5],y[...,5:][...,::-1]],-1)
    temporal=np.stack([(u[:,0]+u[:,1]+u[:,2]+u[:,3])/2.,
                       (u[:,0]-u[:,1]+u[:,2]-u[:,3])/2.,
                       (u[:,0]-u[:,2])/np.sqrt(2.),(u[:,1]-u[:,3])/np.sqrt(2.)],1)
    c=np.cos(np.pi*(np.arange(4)[:,None]+.5)*np.arange(4)[None]/4.)
    c/=np.linalg.norm(c,axis=0)
    np.testing.assert_allclose(temporal.transpose(0,3,1,4,2)@c,d,atol=2.e-7)
    np.testing.assert_allclose(a.T@a,np.eye(160),atol=3.e-7)
    # The primary response uses two disjoint groups, slow then fast.
    old=V.R.templates().numpy()
    raw=temporal.transpose(0,3,4,2,1)
    u=np.einsum("ndsit,ib->ndbst",raw,c)
    slowfast=np.column_stack((u[...,:2].reshape(2,-1),u[...,2:].reshape(2,-1)))
    np.testing.assert_allclose(y.reshape(2,160)@old.T,slowfast,atol=2.e-7)
    q=torch.randn(9,5,4,2,4,dtype=torch.double)
    p=V.Path.scatter(q,torch.randn(9,5,2,2,dtype=q.dtype))
    torch.testing.assert_close(p.square().sum(-1),q.square().sum(-1))
    print("coverage, two permutations, physical frames and paired band rotations passed")


def evaluate_all(device="cpu"):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(7320147)
    r=[torch.randn(120,4,235,device=device)*.046 for _ in range(3)]
    r[-1][:,:,:75]+=.5
    z=torch.cat(r).flatten(0,1)
    x=z[:,:75].contiguous()
    y=z[:,75:]*40.
    w=x[:515].contiguous()
    arms=P.ADDED+("Response.Inward","Strong.Symmetric","Reference.Perceptron","Strong.Cross")
    for m in P.MODES:
        cal=(x,W.C.diagnose(x,m),W.C.core(y/40.),"dev")
        test=(w,W.C.diagnose(w,m),"anon")
        for arm in arms:
            net,objective=U.create(m,arm,r)
            net.to(device).train()
            p,q=net(x)
            loss=objective(p,y,q,net)
            loss.backward()
            assert torch.isfinite(loss) and all(
                a.grad is not None and torch.isfinite(a.grad).all() for a in net.parameters())
            with torch.no_grad():
                v,_=U.create(m,arm)
                v.load_state_dict(net.state_dict(),strict=True)
                v.to(device).eval()
                fields,costs=W.inference(v,arm,test,cal,device)
                if arm==P.NOMINEE:
                    from . import audit
                    audit.check_law(fields)
                torch.testing.assert_close(torch.from_numpy(fields["deep"]),
                                           W.C.core(p[:len(w)]/40.).cpu(),rtol=.001,atol=1.e-5)
                assert all(costs[k]>=0 for k in ("cal_pass","cal_fit","predict","adjustment"))
                print(m,arm,float(loss),sum(a.numel() for a in v.parameters()),flush=True)


if __name__=="__main__":
    import sys
    ordering()
    S.test_exact()
    evaluate_all(sys.argv[1] if len(sys.argv)>1 else "cpu")
