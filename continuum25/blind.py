"""Exterior-only anonymous reader inputs and a checksum receipt.

No references are opened here. The private row permutation is used
only for alignment. It is never supplied as a feature. Different
layouts are disjoint actions after the shared 16-sample pilot.
"""
from pathlib import Path
from hashlib import sha256
import sys,io,json,numpy as np
from . import intake as I
PRIMARY="fd0a0f980477406dcc9b44bd0c34d6c214b51de88602592072cdd5846be25762"
EXTRA="e8945e7f13d9b16b8e432e6068fb62c729b581a8dec9fe88f0906a6d6ea55298"
COUNT=1657
SEED=7373829


def permutation():
    return np.random.default_rng(SEED).permutation(COUNT)


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def merge(root):
    a=root/"views"/"receipts.json"
    b=root/"extra"/"collision.json"
    for f,key in ((a,PRIMARY),(b,EXTRA)):
        if digest(f)!=key or digest(Path(__file__).with_name(f.name))!=key:
            raise ValueError("wrong contract")
    out=root/"anonymous"
    out.mkdir(exist_ok=True)
    proof={}
    first=None
    for mode,ids in I.arrays().items():
        parts=[]
        for f,n in ((a,1588),(b,69)):
            g=f.with_name(mode+".npy")
            h=json.loads(f.read_bytes())["arrays"][mode]
            x=np.load(g,allow_pickle=False)
            if not (h==dict(array=I.tag(x),file=digest(g),positions=I.tag(ids))
                    and x.shape==(n,75)and x.dtype==np.float32 and np.isfinite(x).all()):
                raise ValueError(mode)
            parts.append(x)
        z=np.ascontiguousarray(np.concatenate(parts)[permutation()])
        assert z.shape==(COUNT,75)
        if first is None:
            first=z[:,:16]
        assert np.array_equal(first,z[:,:16])
        data=io.BytesIO()
        np.save(data,z,allow_pickle=False)
        dest=out/g.name
        if not dest.exists():
            dest.write_bytes(data.getvalue())
        assert dest.read_bytes()==data.getvalue()
        proof[mode]=dict(file=digest(dest),positions=I.tag(ids),array=I.tag(z))
    report=dict(count=COUNT,source=[PRIMARY,EXTRA],pilot=I.tag(first),arrays=proof)
    f=out/"anonymous.json"
    content=(json.dumps(report,indent=1)+"\n").encode()
    if not f.is_file():
        f.write_bytes(content)
    assert f.read_bytes()==content
    print(f.name,digest(f))


def load(folder,mode,pin):
    f=folder/"anonymous.json"
    assert digest(f)==pin
    row=json.loads(f.read_bytes())
    assert row["count"]==COUNT and row["source"]==[PRIMARY,EXTRA]
    r=row["arrays"][mode]
    g=folder/(mode+".npy")
    assert digest(g)==r["file"]and I.tag(I.arrays()[mode])==r["positions"]
    x=np.load(g,allow_pickle=False)
    if x.shape!=(COUNT,75)or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError(mode)
    assert I.tag(x)==r["array"]and I.tag(x[:,:16])==row["pilot"]
    return x


if __name__=="__main__":
    merge(Path(sys.argv[1]))
