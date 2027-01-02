"""Replay the authors' image metrics and the predeclared cell scoring rules."""
from pathlib import Path
import sys,json
import torch
import numpy as np
from stage import sha
import skimage
from skimage.metrics import mean_squared_error,peak_signal_noise_ratio,structural_similarity
from metrics526 import bp_metrics,predicted_risk,pressure_metrics
from assessment514 import summary

def check(a,b):
    scores=bp_metrics(torch.from_numpy(a),torch.from_numpy(b))
    vals=[]
    for i,(x,y) in enumerate(zip(a,b)):
        r=float(x.max()-x.min())
        ref={'rmse':np.sqrt(mean_squared_error(y,x)),'mae':np.abs(x-y).mean(),
             'ssim':structural_similarity(y,x,data_range=r),
             'ssim_fixed':structural_similarity(y,x,data_range=1.2),
             'psnr':peak_signal_noise_ratio(y,x,data_range=r),
             'psnr_fixed':peak_signal_noise_ratio(y,x,data_range=1.2)}
        vals.append({k:abs(float(v)-scores[k][i].item()) for k,v in ref.items()})
        for k,e in vals[-1].items():assert e<(.0001 if 'ssim' in k else 1.e-5),(k,e)
    return {k:max(z[k]for z in vals)for k in vals[0]}

def run(home):
    torch.set_num_threads(1)
    torch.manual_seed(917)
    print('skimage',skimage.__version__,flush=True)
    for task in ('sv','sm','rs','rm'):
        def first(path):
            a=np.load(path,mmap_mode='r')
            return a[np.linspace(0,len(a)-1,9).astype(int)].copy()
        x=first(home/'native'/task/'val.npy')
        y=first(home/'cache'/task/'val'/'dense.npy')
        print('deviation',task,check(x,y),flush=True)
        r=torch.randn(5,256,256)
        p,g,s=r*.2+.3,torch.randn_like(r),torch.randn_like(r)
        t=r.sigmoid()
        c=torch.rand_like(r)
        a=pressure_metrics(p,t,predicted_risk(g),c)
        b=summary((p,s,g),t,c,True)
        for k in b:
            assert torch.allclose(a[k],b[k],atol=1.e-7,rtol=1.e-6),k
        assert torch.all(a['stratified']>=a['stratified_oracle']-1.e-7)
    print('verified 36 images, 24 pressure metrics, 3 extra stratified controls',flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
