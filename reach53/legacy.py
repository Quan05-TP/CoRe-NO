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


def reader(source):
    if source is not None:
        assert stamp(source/"pins.sha256")==CODE
        for line in (source/"pins.sha256").read_text().splitlines():
            h,k=line.split("  ")
            assert (source/k).resolve().is_relative_to(source.resolve())
            assert stamp(source/k)==h
        sys.path.insert(0,str(source.resolve()))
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
