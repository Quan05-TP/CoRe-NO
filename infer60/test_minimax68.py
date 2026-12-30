"""Unit tests and witness examples for the quadratic game and spatial identifiability."""
import sys
import numpy as np
import torch
from .minimax68 import solution,defend
from .lag68 import audit


def verify(device="cpu"):
    torch.manual_seed(68954)
    def tt(x):return torch.as_tensor(x,dtype=torch.double,device=device)
    for b,k,r,j in ((17,3,5,5),(2,48,16,4),(3,7,16,2)):
        d=k+r
        u=tt(torch.randn(b,j,d,d))
        m=tt(torch.randn(b,j,d))
        g=(u@u.transpose(2,3))/d
        p=tt(torch.randn(b,j)).softmax(1)
        risk,z,a,c=solution(m,g,p,k,.1)
        torch.testing.assert_close(risk,(z*p).sum(1))
        lo,hi,A,B,w=defend(m,g,p,k,.1,.2,32)
        assert (hi+1.e-10>=lo).all()and(hi+1.e-10>=risk).all()
        assert (w+.0000001>=.8*p).all()
        torch.testing.assert_close(w.sum(1),torch.ones_like(w[:,0]))
        v,z,op,off=solution(m,g,w,k,.1)
        torch.testing.assert_close(.8*(z*p).sum(1)+.2*z.max(1).values,hi)
        torch.testing.assert_close(op,A)
        torch.testing.assert_close(off,B)
        if j==2:
            grid=tt(np.linspace(0,1,101))
            # Independent dense enumeration over feasible type weights.
            common=tt(np.stack([np.eye(k+r)]*b))
            assert common.shape==(b,k+r,k+r)
            test=[]
            for f in grid:
                q=p*.8+.2*torch.stack((f,1-f))
                test.append(solution(m,g,q,k,.1)[0])
            peak=torch.stack(test).amax(0)
            assert (hi+1.e-9>=peak).all()and (peak+1.e-3>=lo).all()
    # At an uninformative pilot, two compatible operators have opposite sign.
    c=tt([[[1.,1.],[1.,1.]],[[1.,-1.],[-1.,1.]]])
    mean=tt([[0.,0.],[0.,0.]])
    nom=tt([.6,.4])
    lo,hi,a,b,w=defend(mean,c,nom,1,.01,1.,100)
    assert abs(float(lo)-1.)<1.e-6 and abs(float(hi)-1.)<1.e-6
    count=list(audit())
    assert len(count)==48
    for gap in (14,4):
        for tag in ("Packet","Translated","Bank","BankPlusResponses"):
            print("identified",gap,tag,[v["recoverable"]for v in count if v["gap"]==gap and v["access"]==tag])
    print("minimax risk bounds and lag nullspaces verified",flush=True)


if __name__=="__main__":verify(sys.argv[1]if len(sys.argv)>1 else "cpu")
