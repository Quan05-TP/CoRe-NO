from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import argparse,json
from . import batch,fit
from atlas import episodes
import torch, numpy as np
from .run import digest


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--root',type=Path,required=True)
 parser.add_argument('--out',type=Path,required=True)
 parser.add_argument('--device',default='cuda:0')
 args=parser.parse_args()
 root,out=args.root,args.out
 assert (out/'finished.json').is_file()
 lock=json.loads((out/'validation-lock.json').read_text())
 rlist=json.loads((out/'study.json').read_text())['spec']['rows']
 device=torch.device(args.device)
 records={}
 for r in rlist:
  if r['track']!='transfer' or r['targets']!=['HX']:continue
  key=r['id']
  if digest(out/'weights'/(key+'.pt'))!=lock['weights'][key]:raise ValueError('changed checkpoint')
  net=fit.build_model(r,None,device)
  net.load_state_dict(torch.load(out/'weights'/(key+'.pt'),weights_only=True,map_location=device))
  net.eval()
  data=episodes.Cases(root,'HX','val')
  source=episodes.Cases(root,'HX','train')
  sd=episodes.scales(source)[1]
  vals={}
  for k in [0,16,64]:
     errs=[]
     with torch.inference_mode():
         for j in range(0,len(data),8):
             rows=[data[i] for i in range(j,min(j+8,len(data)))]
             b,y,sy=batch.pack_frozen(rows,'HX',source,device,dict(r,support_count=k))
             o=net(episodes.reveal(b,sy,episodes.uniform(sy)))
             scale=b['ystd'][:,None,:]/torch.as_tensor(sd[None,None,:],device=device)
             delta=((o['mean']-y)*scale).square().mean(-1)
             errs.extend((delta*b['w']).sum(1).sqrt().tolist())
     vals[str(k)]=dict(mean=np.mean(errs),errors=errs)
     print(key,k,np.mean(errs),flush=True)
  records[key]=vals
 (out/'heldout_validation_only.json').write_text(json.dumps(records,indent=1))

if __name__=='__main__':main()
