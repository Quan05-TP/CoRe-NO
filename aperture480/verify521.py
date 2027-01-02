"""Small independent checks. Execute in cluster Python only."""
from pathlib import Path
import torch
import numpy as np
from project521 import submit_candidates,proposals,expand,Profile,Shape,Recalibrate,Causal
from distortion520 import features,train
from route518 import pack
from reliability import transform

def test():
    torch.set_num_threads(4)
    torch.manual_seed(881)
    src=torch.randn(150,32,320,dtype=torch.complex64)
    t,g=torch.randn(2,150,32)
    assert (features(src)-features(transform(src,t,g))).abs().mean()<.00005
    a=expand(src)
    b=expand(src)
    assert torch.equal(a,b)
    net=train(src,steps=3,epochs=1)
    batch=a[:5]
    prof=Profile(src[:,:,:64],strength=.01,n=100)
    arr=submit_candidates(prof,batch)
    ref=Shape(src[:82])
    z=pack(arr,batch,ref)
    gate=Recalibrate(z.shape[1])
    gate.standardize(z)
    out,v=proposals(batch,arr,(ref,gate,net))
    assert v.shape==(5,13) and torch.isfinite(v).all()
    assert torch.allclose(out['uncal'],batch,rtol=0,atol=0)
    assert set(out)=={'uncal','timing','filter','auto'}
    for k,w in out.items():
        assert w.shape==batch.shape and torch.isfinite(w).all()
    assert torch.allclose(out['auto'],v[:,10,None,None]*out['filter']+
        (1.-v[:,10,None,None])*out['timing'],rtol=.0001,atol=.00001)
    print('policy OK',tuple(z.shape),tuple(v.shape))

if __name__=='__main__':test()
