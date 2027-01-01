"""Subject-disjoint measured array access, on GPFS. Development signal diagnostics CPU only."""
import io,zipfile,sys,math
from pathlib import Path
import numpy as np
import h5py
from .registry import ar,save,table
from . import fetch382 as a
from .report69 import archive
ROOT="acquire386a"
LOCKS=["e0ef447fead61d9bce2790a7db10867a34e106bde363c5c84d15bf72fc6ce4fb","dfe12a022348c7571db4fb7d449e94f5ada264acc957cf4ed2b9e78e3bb90feb"]
WL=(700,750,800,850,900)
DEV=("P.5.1","P.5.10.2","P.5.10.3","P.5.11","P.5.13","P.5.14")
DEVICE=("invision","tropus")
N=(256,512)
T=(2030,2094)
C=(1489.,1480.)
FS=40000000.
MASKS=("sparse","gap")
def serial(s):return int(s.split(".")[2])
def mask(n,kind):
    ids=np.arange(n)
    assert kind in MASKS
    if kind=="sparse":tr=ids[::2]
    else:
        out=ids[(ids<3*n//8)|(ids>=5*n//8)]
        tr=out[np.arange(len(out))%3!=1]
    te=np.setdiff1d(ids,tr)
    assert len(te)==len(tr)==n//2
    return tr,te
class Device:
    def __init__(self,home,i):
        p=home/a.ROOT/f"part{i}.json"
        assert ar.stamp(p)==LOCKS[i]
        r=ar.get(p)
        src=p.parent/r["name"]
        assert ar.stamp(src)==r["sha"] and r["md"]==a.TASK[i][-1]
        self.z=zipfile.ZipFile(src)
        self.names={}
        for path in r["files"]:
            subject,wl,tail=Path(path).name.split("_")
            assert tail=="ipasc.hdf5"
            self.names[subject,int(wl)]=path
        self.ids=sorted({q[0]for q in self.names})
        assert len(self.ids)==30 and tuple(self.ids[:6])==DEV
        assert not(set(map(serial,DEV))&set(map(serial,self.ids[6:])))
        assert len(self.names)==150 and all((p,wl)in self.names for p in self.ids for wl in WL)
        self.i=i
        self.n=N[i];self.t=T[i];self.c=C[i]
        self.sites=self.geometry(self.ids[0],WL[0])
        assert self.sites.shape==(self.n,2)
        self.angle=np.unwrap(np.arctan2(self.sites[:,1],self.sites[:,0]))
        pitch=np.diff(self.angle)
        if pitch.mean()<0:self.angle=-self.angle
        assert np.diff(self.angle).min()>0
        self.radius=np.linalg.norm(self.sites,axis=1)
        assert self.radius.std()<1.e-7
    def file(self,obj,wl):return h5py.File(io.BytesIO(self.z.read(self.names[obj,wl])),"r")
    def geometry(self,obj,wl):
        with self.file(obj,wl)as f:
            g=f["meta_data_device/detectors"]
            pts=np.stack([g[k]["detector_position"][()]for k in sorted(g)])
        assert np.abs(pts[:,1]).max()<1.e-8
        return pts[:,[0,2]]
    def trace(self,obj,wl,sites):
        with self.file(obj,wl)as f:
            m=f["meta_data"]
            assert float(m["acquisition_wavelengths"][()])==wl
            assert float(m["ad_sampling_rate"][()])==FS
            energy=float(np.asarray(m["pulse_energy"][()]).reshape(-1)[0])
            x=f["binary_time_series_data"]
            assert tuple(x.shape)==(self.n,self.t,1,1)
            y=x[sites,:,0,0]
            assert np.isfinite(y).all()
        return y/(energy if math.isfinite(energy)and energy>0 else 1.),energy
    def observed(self,obj,kind):
        tr,_=mask(self.n,kind)
        return np.stack([self.trace(obj,wl,tr)[0]for wl in WL])
    def development(self,obj):
        assert obj in DEV
        return np.stack([self.trace(obj,wl,slice(None))[0]for wl in WL])
def diagnostics(root,home,i):
    d=Device(home,i)
    rows=[];signals=[]
    for obj in DEV:
        y=d.development(obj)
        for j,wl in enumerate(WL):
            assert np.max(abs(d.geometry(obj,wl)-d.sites))<1.e-7
            x=y[j]
            x=x-x.mean(1,keepdims=True)
            power=(x*x).mean(0)
            peak=np.argsort(power)[-1]
            ed=np.cumsum(power)/power.sum()
            q=np.searchsorted(ed,[.05,.25,.50,.75,.95])
            f=np.fft.rfftfreq(x.shape[1],1./FS)
            ef=(abs(np.fft.rfft(x))**2).mean(0)
            amp=np.linalg.norm(x,axis=1)
            a=ef/ef.sum()
            row=dict(i=i,obj=obj,wl=wl,t05=q[0],t25=q[1],t50=q[2],t75=q[3],t95=q[4],peak=peak,
                center=d.radius.mean()*FS/d.c,below03=a[f<.3e6].sum(),below15=a[f<1.5e6].sum(),
                below7=a[f<7.e6].sum(),low=amp.min()/np.median(amp),high=amp.max()/np.median(amp),
                median=np.median(amp),zeros=int((amp==0).sum()),pitch=np.median(np.diff(d.angle)))
            rows.append(row)
            if j==2:
                signals.append(x)
                print(obj,*q,peak,*[round(row[k],3)for k in ("below03","below15","below7","low","high")])
    x=np.mean(np.stack(signals)**2,axis=(0,1))
    print("strongest bins",np.argsort([x[k:k+30].mean()for k in range(0,len(x),30)])[-10:]*30)
    print("radius",np.mean(d.radius)*FS/d.c,"early power",x[:64].sum()/x.sum())
    ar.put(root/f"geometry{i}.json",dict(ids=d.ids,rad=d.radius.mean(),n=d.n,c=d.c,t=d.t,records=[
         {k:(v.item()if isinstance(v,np.generic)else v)for k,v in r.items()}for r in rows]))
    print("end",i,flush=True)
def summary(root,home):
    meta=[ar.get(root/f"geometry{i}.json")for i in range(2)]
    assert meta[0]["ids"]==meta[1]["ids"]
    table(root/"signals.csv",[r for m in meta for r in m["records"]])
    ar.put(root/"sealed.json",dict(sources=LOCKS,files=[ar.stamp(root/f"geometry{i}.json")for i in range(2)],
         ids=meta[0]["ids"],dev=DEV,diagnostics=ar.stamp(root/"signals.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["signals.csv","sealed.json"],"pack386_")
if __name__=="__main__":
    home=Path(sys.argv[1])
    root=home/ROOT
    root.mkdir(exist_ok=True)
    if sys.argv[2]=="summary":summary(root,home)
    else:diagnostics(root,home,int(sys.argv[2]))
