"""Out-of-era diagnostic restricted to the old Cross task, without refitting."""
from pathlib import Path
import sys
import numpy as np
import torch
from .geometry import CORE,CROSS
from . import protocol as p
from .archive import stamp,get
from .predict import bundle,already,store,BATCH
from .measure import observe
from .budget import clock,configure
from .small import old_state

CODE="623b520137fe327ab423278c93d9d2ecc740654b31c03108deb188cb29251b9e"
MODULE="671ec08a2bcb252d037ac2aa5473f19044e6fcca5b1e418117a22b445743aab6"
DEPENDENCIES=(
    "1e124f2d9eb42fde2c71a047368a46b928cc1b499f965349d4f1d1d7a640be31",
    "6be457463821ef7e91898a24c6fa2320e9b33d0d5040e7e13bcb06ebbb6a3b10",
    "5b062a40d5687c53dadac7d6f5c9e55b6cf091a07f578ad473c891a11d6dd5d4",
    "4f74b2a30c8f538a150ed32256f7b42eb85c3d1f48bd1527f1c6b95f640d03f7",
    "a38281a1e1b8cecb7b577db8012299694ad96e06694260f7a97575ca687dc2f8",
)


def reader(source):
    if source is not None:
        roots=[]
        for key in (CODE,)+DEPENDENCIES:
            src=source if key==CODE else source.parent/("src"+key[:10])
            assert stamp(src/"pins.sha256")==key
            for line in (src/"pins.sha256").read_text().splitlines():
                h,k=line.split("  ")
                assert (src/k).resolve().is_relative_to(src.resolve())
                assert stamp(src/k)==h
            roots.append(str(src.resolve()))
        sys.path[:0]=roots
    from interval46 import geometry as g
    from interior50 import lift
    assert stamp(lift.__file__)==MODULE
    assert np.array_equal(np.asarray(CORE)+10,np.asarray(g.CORE))
    assert np.array_equal(CROSS.xy()+10,np.asarray(g.points("Cross")))
    return lift.Lift("Cross","Lift")


@torch.no_grad()
def replay(dest,inputs,archive,slots,source=None,device="cpu"):
    net=reader(source).to(device).eval()
    cell=p.groups()["cross"][0]
    for slot in slots:
        f=archive/"models"/f"Cross_Lift_{slot}.pt"
        doc=get(f.with_suffix(".json"))
        assert doc["slot"]==slot and doc["weights"]==stamp(f) and doc["code"]==CODE
        states=old_state(f,"cpu")
        for name in p.NAMES:
            x,t,key=bundle(inputs,name)
            packet=observe(x,t,cell,name)
            assert packet.mask.all()and packet.lead==0
            q=torch.as_tensor(packet.data[:,:75],device=device)
            for tick in p.MILESTONES:
                meta=dest/name/f"legacy_{slot}_{tick}.json"
                if already(meta,key):
                    assert get(meta)["weights"]==doc["weights"]
                    continue
                net.load_state_dict(states[tick])
                start=clock(device)
                v=torch.cat([net(z)[:,0] for z in q.split(BATCH)])
                elapsed=clock(device)-start
                store(meta,key,dict(pred=v.cpu().numpy()),weights=doc["weights"],
                      seconds=elapsed,tick=tick,slot=slot,code=CODE,cell=cell)
            print("legacy",slot,name,flush=True)


if __name__=="__main__":
    configure()
    dest,inputs,archive,source=map(Path,sys.argv[1:5])
    replay(dest,inputs,archive,list(map(int,sys.argv[5:])),source)
