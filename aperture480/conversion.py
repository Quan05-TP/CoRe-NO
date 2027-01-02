"""Run under TF 2.15.1 with numpy, on the cluster only.

Read the pinned OADAT pretrained SavedModels. Save a conversion fixture with
independent test patterns, along with the original TensorFlow predictions.
"""
from pathlib import Path
import numpy as np
import sys,hashlib,json,gc
import tensorflow as tf

def main(top):
    src=top/'upstream'
    out=top/'converted'
    out.mkdir(exist_ok=True)
    meta=json.loads((src/'oadat.json').read_bytes())
    if meta['commit']!='200b7e905456d642c54d4fac48602b3166cc727a':
        raise ValueError('unexpected release')
    for key,sha in meta['sha256'].items():
        assert hashlib.sha256((src/'oadat'/key).read_bytes()).hexdigest()==sha
    rng=np.random.default_rng(14391)
    x=rng.normal(.01,.135,(4,256,256,1)).clip(-.2,1).astype('float32')
    x[0]=0
    x[1]=np.linspace(-.2,1,256,dtype='float32').reshape(1,256,1)
    x[2,::13,::7,0]=1
    for role,task in [('sv','scd_ss32,vc'),('sm','scd_ss32,ms'),('rs','swfd_ss32,sc'),('rm','swfd_ss32,ms')]:
        root=[src/'oadat'/Path(name).parent for name in meta['sha256']
              if name.endswith('/saved_model.pb') and task in name]
        assert len(root)==1
        model=tf.saved_model.load(str(root[0]))
        pred=model(tf.convert_to_tensor(x),training=False).numpy()
        params={v.name.split(':')[0]:v.numpy()for v in model.variables}
        assert len(params)==148 and np.isfinite(pred).all() and x.shape==pred.shape
        target=out/(role+'.npz')
        with target.open('xb')as f:np.savez(f,source=x,expected=pred,**params)
        print(role,hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)
        del model
        gc.collect()

if __name__=='__main__':main(Path(sys.argv[1]))
