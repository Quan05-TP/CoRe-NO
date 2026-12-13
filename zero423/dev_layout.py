"""Development-only rotating-probe validation. The extra F control is outside the matrix."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from engine import fit,evaluate,make,dump,load
from episodes import View,digest,require
from run import inspect_data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--replay',action='store_true',help='Read existing development checkpoints and verify their validation scores')
    a=p.parse_args()
    torch.set_num_threads(1)
    device=torch.device('cpu')
    signature=inspect_data(a.data,'LR',True,False)
    tr=View(a.data,'LR','train')
    va=View(a.data,'LR','val',tr)
    require((tr.n,va.n,tr.Q,va.Q)==(3159,790,42,42) and va.q.ndim==3,'expected rotating probes')
    args=SimpleNamespace(data=a.data,width=64,steps=500,validate=100,support=4,queries=42,
              chunk=512,batch=16,lr=.001,support_points=42,val_cases=0,bf16=False)
    meta=dict(scope='Exploratory validation only. F is an extra control outside the 423-row matrix. No central labels.',
              source=signature,train=tr.n,validation=va.n,models={})
    for method in ('P','S','DK','MIMO','F'):
        name='LR-F-dev-13' if method=='F' else 'LR-'+method+'-13'
        row=dict(task='LR',method=method,seed=13,run=name)
        folder=a.out/name
        rec=load(folder/'fit.json') if a.replay else fit(row,folder,args,device)
        checkpoint=folder/rec['checkpoint']
        require(digest(checkpoint)==rec['sha256'] and rec['run']==name and rec['seed']==13,'checkpoint mismatch')
        require([v['step'] for v in rec['history']]==list(range(100,501,100)),'step count mismatch')
        net=make(row,tr,args,device)
        net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        err=evaluate(net,tr,va,args,device,13)['error']
        require(np.isclose(err,min(h['score'] for h in rec['history']),rtol=1e-4),'validation replay mismatch')
        meta['models'][method]=dict(nrmse=err)
        print(method,err,flush=True)
    dump(a.out/'validation.json',meta)


if __name__=='__main__':main()
