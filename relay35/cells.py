"""Independent reduced 3D fluid starts with multiple observation widths.

At each simulation age sample two widths, both horizontal and vertical
planes, and multiple sampling clocks using a common physical cutoff.
Additional independent starts decrease repeated exposure to a few
thermal rolls. None of these are evaluation DNS.
"""
import torch
import numpy as np
from escape30 import curriculum
from reach33.widths import Sample
from relay34.material import MODE,save
from aperture32.data import FIXED
from aperture32.sources import read_frames


@torch.no_grad()
def integrate(folder,split,device="cuda",batches=None,batch=32,side=32,h=20,copies=8,skip=0):
    assert copies%4==0
    torch.set_num_threads(1)
    seed=3513119+8017*("Study","Cal","Check").index(split)
    if batches is None:batches={"Study":32,"Cal":4,"Check":4}[split]
    path=folder/("Cross"+split+".npz")
    if path.is_file():return
    widths=(32,20)
    gaps=(5,16,40)
    assert side==32
    ages=(430,720,1070,1470)
    err=np.zeros(2)
    values=[]
    idx=torch.as_tensor(np.r_[FIXED,333:493],dtype=torch.long,device=device)
    with curriculum.exact():
        a=Sample(batch,device,seed,side,h)
        a.maps(widths)
        for j in range(skip+batches):
            a.reset()
            pick=lambda n:torch.randint(n,(batch,copies),generator=a.g,device=device)
            start=h//4
            center=torch.stack([pick(side),pick(side),pick(h-2*start-1)+start],-1)
            if j<skip:continue
            age=ages[j%4]
            # Change both time and length on a common start, without
            # injecting an independent realization of the unresolved flow.
            need={age+i*g for g in gaps for i in range(-4,3)}
            timeline={}
            for tick in range(max(need)+1):
                if tick in need:timeline[tick]=a.views(center)
                if tick<max(need):a.step()
            err=np.maximum(err,a.error())
            assert np.isfinite(err).all()and err.max()<5.e-5
            rows=[]
            for g in gaps:
                s=torch.stack([timeline[age+i*g]for i in range(-4,3)],4)
                z=read_frames(s).index_select(-1,idx)
                rows.append(z)
            v=torch.stack(rows,1).swapaxes(3,4)
            assert v.shape==(batch,len(gaps),2,2,copies,235)
            assert torch.equal(v[...,:8],v[:,:1,...,:8].expand_as(v[...,:8]))
            assert v.abs().max()<5. and torch.isfinite(v).all()
            values.append(v.reshape(-1,4,235).cpu().numpy())
            print("cells",split,j+1,batches,age,*np.round(err,8),flush=True)
    save(path,np.concatenate(values),gaps=gaps,widths=widths,seed=seed,batch=batch,
        side=side,h=h,copies=copies,error=err,ages=np.resize(ages,skip+batches)[skip:])
