"""Forward test on three public P-wave velocity models. No target-conditioned choices."""
from pathlib import Path
import io,sys,tarfile
import numpy as np
import torch
from scipy.ndimage import map_coordinates
from escape30 import soundcheck as S
from escape30.curriculum import exact
from . import rocks
from inverse29.sampling import deposit,saved,uniform
from observatory.h15.ranges import sha


def arrays(root,name):
    path=rocks.archive(root,name,4)
    if name=="Viking":
        a=np.load(path,allow_pickle=False)
        assert a.shape==(320,2285) and a.dtype==np.float64
        yield a.T.copy(),12.5,0
        return
    with tarfile.open(path,"r:gz")as f:
        if name=="Overthrust":
            file,=[m for m in f if m.name.endswith("/overthrust.vites")]
            assert file.isfile() and file.size==4*801*801*187
            with f.extractfile(file)as fp:
                a=np.frombuffer(fp.read(),dtype=">f4").reshape(187,801,801)
            for j in (100,300,500,700):yield a[:,j,:].T.astype(float),25.,j
            return
        assert name=="Marmousi"
        file=f.getmember("elastic-marmousi-model/model/MODEL_P-WAVE_VELOCITY_1.25m.segy.tar.gz")
        assert file.isfile() and file.size==1924512
        with tarfile.open(fileobj=io.BytesIO(f.extractfile(file).read()),mode="r:gz")as h:
            member=h.getmember("MODEL_P-WAVE_VELOCITY_1.25m.segy")
            assert member.isfile() and member.size==3600+13601*(240+4*2801)
            with h.extractfile(member)as fp:
                header=fp.read(3600)
                assert header[3220:3226]==bytes.fromhex("0af10af10001")
                raw=np.frombuffer(fp.read(),dtype=">u4").reshape(13601,-1)[:,60:]
            assert (raw>>31==0).all()
            # SEG-Y format 1 uses a 24-bit IBM mantissa and biased base-16 exponent.
            out=np.empty(raw.shape,dtype=np.float32)
            for i in range(0,len(raw),256):
                u=raw[i:i+256]
                out[i:i+256]=(u&0xffffff).astype(float)*np.exp2(4*((u>>24).astype(float)-64)-24)
            assert out[0,0]==1500.
            yield out,1.25,0


def boxes(a,dh):
    center=(a.shape[0]-1)*np.linspace(.2,.8,12)
    x=center[:,None,None]+(np.arange(368)-184.)[None,:,None]*10./dh
    z=np.arange(304)[None,None,:]*10./dh
    assert 0<x.min()<x.max()<len(a)-1 and z.max()<a.shape[1]-1
    assert np.isfinite(a).all() and 0.<a.min()<a.max()<9000.
    v=map_coordinates(a,np.broadcast_arrays(x,z),order=1,mode="constant").astype(np.float32)
    return v*.001,center*dh


def view(tr,width):
    q=uniform(width)
    x,z=184-width//2,144-width//2
    return q@tr[:,:,x:x+width,z:z+width]@q.T


def integrate(v,device="cuda"):
    # Coefficient bound for the eighth-order negative second derivative
    # at Nyquist. The 2D Fourier symbol contributes twice the 1D bound.
    eig=-float((S.kernel("cpu").double()*torch.tensor([1.,-1.]*4+[1.])).sum())
    assert eig>6.
    ratio=v.max()*.10*np.sqrt(2*eig)/2.
    assert ratio<1.,("requires smaller step",v.max(),ratio)
    waves=S.signal(device)[[0,2,4]].repeat(len(v),1)
    grid=torch.as_tensor(np.repeat(v,3,0),device=device)
    source=torch.full((len(waves),),184,dtype=torch.long,device=device)
    with torch.no_grad(),exact():
        tr=S.evolve(grid,waves,source,device)
    assert tr.shape==(36,9,368,304) and torch.isfinite(tr).all()
    return tr.cpu().numpy(),float(ratio)


def compute(root,name):
    if saved(root/"records",name):return
    cases,ids,dates,metadata=[],[],[],[]
    for a,dh,j in arrays(root,name):
        v,x=boxes(a,dh)
        print(name,j,a.shape,v.min(),v.max(),flush=True)
        tr,fraction=integrate(v)
        # Order section, shot, pulse, time, aperture.
        group=np.stack([view(tr,n)for n in (120,200)],1)
        grp=np.stack([group[:,:,start:start+7]for start in (0,2)],1)
        cases.extend(grp.reshape(-1,7,20,20))
        for shot in range(12):
            for band in (6,12,25):
                for origin in (840,924):
                    for width in (120,200):
                        ids.append(f"{name}-{j}-{shot}-{band}-{origin}-{width}")
                        dates.append((origin+42*np.arange(-4,3))*.001)
        metadata.append(dict(section=j,source_m=x.tolist(),speed=sha(v.tobytes()),dx=dh,
             min=float(v.min()),max=float(v.max()),cfl_fraction=fraction))
    file,_,digest=rocks.FILES[name]
    deposit(root/"records",name,cases,ids,np.array(dates),url=rocks.BASE+file,oid=digest,fields=metadata)
    print("saved",name,len(ids),flush=True)


if __name__=="__main__":
    for key in sys.argv[2:] or rocks.FILES:compute(Path(sys.argv[1]),key)
