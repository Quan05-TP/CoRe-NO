"""Split curator. Copy only the external query frames and metadata hashes."""
from pathlib import Path
import json,shutil,sys
from observatory.inputs import sha
from . import prepare

DIRS=dict(Acoustic="acoustic",RB="convection")

def stage(source,run,development=False):
    if (run/"labels").exists() or (run/"seal.json").exists():
        raise ValueError("closed")
    folder=run/"data"
    folder.mkdir(exist_ok=True,parents=True)
    files,labels={},{}
    for t,d in DIRS.items():
        for k in prepare.N:
            if development and k=="test":
                continue
            f=source/d/(k+".npz")
            item=json.loads(f.with_suffix(".json").read_bytes())["files"]
            if sha(f)!=item[f.name]:
                raise ValueError("archive checksum")
            name=t+"."+f.name
            target=folder/name
            if not target.exists():
                shutil.copyfile(f,target)
            if sha(target)!=sha(f):
                raise ValueError("input changed")
            files[name]=sha(f)
            if k=="test":
                labels[t+".npz"]=item["labels/test.npz"]
    (run/"inventory.json").write_text(json.dumps(files,sort_keys=True))
    if not development:
        (run/"responses.json").write_text(json.dumps(labels,sort_keys=True))
    for t in DIRS:
        groups=set()
        for k in prepare.N:
            if development and k=="test":
                continue
            batch=prepare.load(run,t,k)
            if groups.intersection(batch["group"]):
                raise ValueError("split overlap")
            groups.update(batch["group"])

if __name__=="__main__":
    stage(Path(sys.argv[1]),Path(sys.argv[2]),"--development" in sys.argv[3:])
