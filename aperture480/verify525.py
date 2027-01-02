"""Run response, leakage and differentiability fixtures on the compute node."""
import torch
from contexts524 import windows,synth,predict,add_stats,solve,folds
from imaging525 import MODES,Translation,loss

def check():
    torch.manual_seed(5341)
    torch.set_num_threads(1)
    x=torch.rand(5,256,256)
    w,r=windows(x)
    assert (synth(w*r)-x).abs().max()<1.e-5
    stats={}
    add_stats(x,x,stats)
    pred=predict(solve([stats]),x)
    assert pred.shape==(5,3,256,256) and torch.isfinite(pred).all()
    for m in MODES:
        net=Translation(m,8,1)
        a,b,c=loss(net,x[:2],pred[:2],x[3:])
        a.backward()
        assert torch.isfinite(a)and all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters())
        with torch.no_grad():
            z=net(x[:2],pred[:2])[0]
            # Targets may affect the auxiliary loss only.
            assert torch.equal(net(x[:2],pred[:2],x[2:4])[0],z)
            if m=='deep':
                assert torch.equal(net(x[:2],pred[:2]*0.)[0],z)
        print('test',m,float(a),flush=True)
    print('ok',len(MODES))

if __name__=='__main__':check()
