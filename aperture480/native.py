"""Original TensorFlow OADAT inference. This module can read sparse BP only."""
from pathlib import Path
import argparse,sys,time,os,json,hashlib
import numpy as np
import tensorflow as tf

NAMES={'sv':'scd_ss32,vc','sm':'scd_ss32,ms','rs':'swfd_ss32,sc','rm':'swfd_ss32,ms'}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def infer(root,task,splits,wait):
    src=root/'upstream'
    cfg=json.loads((src/'oadat.json').read_bytes())
    assert cfg['commit']=='200b7e905456d642c54d4fac48602b3166cc727a'
    path=src/'oadat'
    entries=[s for s in cfg['sha256'] if NAMES[task] in s]
    assert len(entries)==3
    for s in entries:assert sha(path/s)==cfg['sha256'][s]
    base=[(path/s).parent for s in entries if s.endswith('.pb')]
    assert len(base)==1
    out=root/'native'/task
    out.mkdir(parents=True,exist_ok=True)
    model=tf.saved_model.load(str(base[0]))
    print('ready',task,tf.__version__,flush=True)
    end=time.perf_counter()+wait
    for split in splits:
        assert split in ('val','test')
        dest=out/(split+'.npy')
        marker=out/(split+'.json')
        if marker.exists():
            assert json.loads(marker.read_bytes())['sha256']==sha(dest)
            continue
        cache=root/'cache'/task/split
        while not (cache/'sparse.json').exists():
            if time.perf_counter()>end:raise TimeoutError(task)
            time.sleep(5)
        inputs=cache/'sparse.npy'
        rec=json.loads((cache/'sparse.json').read_bytes())
        assert sha(inputs)==rec['sha256']
        x=np.load(inputs,mmap_mode='r')
        assert list(x.shape)==rec['shape']
        tmp=out/(split+'.part')
        p=np.lib.format.open_memmap(tmp,mode='w+',shape=x.shape,dtype='float32')
        t=time.perf_counter()
        for j in range(0,len(x),8):
            y=model(tf.convert_to_tensor(x[j:j+8,:,:,None]),training=False).numpy()
            assert np.isfinite(y).all()
            p[j:j+8]=y[...,0]
            if j==0 or j%512==0:print(task,split,j,len(x),round(time.perf_counter()-t,3),flush=True)
        elapsed=time.perf_counter()-t
        p.flush()
        del p
        os.replace(tmp,dest)
        r=dict(version=tf.__version__,source=cfg['commit'],inputs=rec['sha256'],shape=rec['shape'],
               sha256=sha(dest),elapsed=elapsed,task=task,split=split,weights={s:cfg['sha256'][s]for s in entries})
        marker.with_suffix('.tmp').write_text(json.dumps(r,sort_keys=True)+'\n')
        os.replace(marker.with_suffix('.tmp'),marker)
        print('complete',task,split,r['sha256'],round(elapsed,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=NAMES.keys())
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--wait',type=int,default=24000)
    p.add_argument('--splits',nargs='+',choices=('val','test'),default=['val','test'])
    a=p.parse_args()
    infer(a.root,a.task,a.splits,a.wait)
