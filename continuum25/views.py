"""Project H25 exterior histories and commit to new arrays without targets.

A curator checks custodial hashes but writes only scalar observations.
Each reader receives one 75-point array. Complete rows for different
actions are not side information. Do not use the files to tune a design.
"""
from pathlib import Path
import json,sys,zlib
import numpy as np
from . import intake as I, reserve as R, filtered as F, porous as D
PIN="339f4429931cb4cbe6a195ee804f13591cd91130967229202da30b86d2f79dd9"


def history(root):
    raw=root/"sealed"
    assert R.digest(Path(__file__).with_name("catalog.json"))==PIN
    assert R.digest(root/"contracts"/"catalog.json")==PIN
    catalog=R.doc(root/"contracts"/"catalog.json")
    grid=I.sites()
    i,j,t=grid.T
    rows=[]
    for name,k,tag,inp,_ in catalog["items"]:
        p=raw/name/"proof"/f"{k}.json"
        a=raw/name/"cache"/f"{k}.npz"
        if R.digest(p)!=tag or R.digest(a)!=inp:
            raise ValueError("altered provenance")
        proof=R.doc(p)
        with np.load(a,allow_pickle=False)as f:
            x=f["x"]
        if name in R.WAVES:
            if x.shape!=(13,20,20) or np.any(x[:,5:15,5:15]):
                raise ValueError("bad mask")
            h=x[12+t,i,j][None]
        else:
            if name==R.STRESS:
                path=root/"dns25"/"filtered.npy"
                crc=0
                with path.open("rb")as g:
                    for s in iter(lambda:g.read(1024*1024),b""):
                        crc=zlib.crc32(s,crc)
                if crc!=F.CHECK:
                    raise ValueError("DNS file changed")
                data=np.load(path,allow_pickle=False,mmap_mode="r")
                # Skip both unavailable times before spatial pooling.
                pre=data.reshape(33,64,536,15)[:,:,:,:13].reshape(33,64,-1)
                b=F.downsample(pre).astype("<f4").reshape(536,13,20,20)
            elif name==D.FOLDER:
                frames=[]
                for l,time in enumerate(D.TIMES[:13]):
                    with np.load(root/"staging"/name/str(k)/f"{time}.npz",allow_pickle=False)as f:
                        if str(f["channel"])!=proof["channels"][l]or str(f["digest"])!=proof["members"][l]:
                            raise ValueError("member mismatch")
                        frames.append(f["frame"])
                b=np.stack(frames)[None]
            else:
                raise ValueError("unknown source")
            b[:,:,5:15,5:15]=0.
            h=b[:,12+t,i,j]
            if not np.array_equal(h[:,:124],x):
                raise ValueError("old inputs")
        rows.append(h)
    z=np.ascontiguousarray(np.concatenate(rows)[R.order()])
    assert tuple(z.shape)==(sum(R.SIZES),813)and z.dtype==np.float32
    if not np.isfinite(z).all()or I.tag(z[:,:124])!=catalog["digest"]:
        raise ValueError("history or order")
    return z


def materialize(root):
    z=history(root)
    folder=root/"views"
    folder.mkdir(exist_ok=True)
    tags={}
    for m,ids in I.arrays().items():
        a=np.ascontiguousarray(z[:,ids])
        path=folder/(m+".npy")
        if not path.exists():
            with path.open("xb")as f:
                np.save(f,a,allow_pickle=False)
        assert np.array_equal(np.load(path,allow_pickle=False),a)
        if m in R.B.MODES:
            assert np.array_equal(a,np.load(root/"contracts"/path.name,allow_pickle=False))
        tags[m]=dict(array=I.tag(a),positions=I.tag(ids),file=R.digest(path))
    out=folder/"receipts.json"
    proof=dict(reserve=PIN,arrays=tags,shape=list(a.shape))
    if out.exists()and R.doc(out)!=proof:
        raise ValueError("old receipt")
    out.write_bytes((json.dumps(proof,indent=1)+"\n").encode())
    print("approved views",len(tags),proof["shape"],R.digest(out))


if __name__=="__main__":
    materialize(Path(sys.argv[1]))
