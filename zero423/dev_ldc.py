"""Validation-only LDC diagnostics. Does not open test labels or create a freeze."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from engine import fit,evaluate,make,dump,load
from episodes import View,digest,require
from schedule import design
from run import inspect_data


def controls(tr,va):
    require(tr.q.ndim==2 and np.array_equal(tr.q,va.q),'requires fixed validation probes')
    X=tr.observations(np.arange(tr.n)).reshape(tr.n,-1).astype(float)
    U=va.observations(np.arange(va.n)).reshape(va.n,-1).astype(float)
    Y=((tr.y-tr.ym)/tr.ys).reshape(tr.n,-1)
    V=((va.y-tr.ym)/tr.ys).reshape(va.n,-1)
    mu=Y.mean(0)
    x0=X.mean(0)
    X-=x0
    U-=x0
    w=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@(Y-mu))
    return dict(train_mean=float(np.sqrt(np.mean((V-mu)**2))),
                ridge_lambda1=float(np.sqrt(np.mean((V-mu-U@w)**2))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    torch.set_num_threads(1)
    device=torch.device(a.device)
    a.out.mkdir(parents=True,exist_ok=True)
    signature=inspect_data(a.data,'LDC',True,False)
    tr=View(a.data,'LDC','train')
    va=View(a.data,'LDC','val',tr)
    require((tr.n,va.n)==(3159,790),'expected full development split')
    args=SimpleNamespace(data=a.data,width=64,steps=500,validate=100,support=4,queries=42,
              chunk=512,batch=16,lr=.001,support_points=42,val_cases=0,bf16=False)
    meta=dict(scope='Validation only, fixed sparse probes. Not central-region performance.',
              source=signature,train=tr.n,validation=va.n,controls=controls(tr,va),models={})
    # A deterministic derangement within the validation fold. Same support for both passes.
    order=np.random.default_rng(31).permutation(va.n)
    perm=np.empty_like(order)
    perm[order]=np.roll(order,1)
    for method in ('P','MIMO','F','I','S','D','B'):
        row=next(r for r in design() if r['task']=='LDC' and r['method']==method and r['seed']==13)
        folder=a.out/row['run']
        rec=fit(row,folder,args,device)
        checkpoint=folder/rec['checkpoint']
        require(digest(checkpoint)==rec['sha256'],'checkpoint mismatch')
        net=make(row,tr,args,device)
        net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        def val(x=None):
            return evaluate(net,tr,va,args,device,13,x_override=x)['error']
        err=val()
        require(np.isclose(err,min(h['score'] for h in rec['history']),rtol=1e-4),'validation replay mismatch')
        meta['models'][method]=dict(nrmse=err,shuffled_nrmse=val(va.x[perm]))
        print(method,meta['models'][method],flush=True)
    dump(a.out/'validation.json',meta)


if __name__=='__main__':main()
