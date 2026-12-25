"""Reproduce the development analysis. Never read a post-H29 target."""
import csv,json,shutil
from pathlib import Path
from . import data,gaussian,train,multiview,router
from . import sources,sound,shot
SEEDS=(324701,324749,324839)
OTHER=("H31March","H31LiftNative","H31SymWide","H31DynamicCouple")
FIRST=("fixed","Difficult","Tracks","Pairs","Joint","Trace","Spectral",
       "TracksA","Worst","random0","pilotGreedy","Flow","Wave","Tangent")
REPEAT=("fixed","Tracks","Spectral","TracksA","random0")


def generate(root):
    for name,seed,n,opts in [
        ("Study",3217513,24,{}),("Cal",3217939,8,{}),
        ("Check",3218099,8,dict(side=32,h=20,batch=16,varied=False))]:
        target=root/("flow"+name+".npz")
        if not target.exists():sources.convection(target,seed,n,**opts)
    for i,(name,n,sides)in enumerate([
            ("Study",96,(60,80,100,120)),("Cal",24,(60,80,100,120)),
            ("Check",16,(96,128))]):
        for k,law in enumerate(("Layer","Gauss")):
            path=root/(law+name+".npz")
            if not path.exists():sound.simulate(path,3226013+500*i+200*k,k==0,n,sides=sides)
        path=root/("Shot"+name+".npz")
        if not path.exists():shot.simulate(path,3229091+234*i,(64,16,12)[i])


def join(root):
    clocks=[]
    for folder,n,m in (("fits",36,50),("shared",6,200)):
        output=[]
        files=sorted((root/folder).glob("*.csv"))
        assert len(files)==n
        for f in files:
            with f.open()as h:rows=list(csv.DictReader(h))
            assert len(rows)==m
            output.extend(rows)
            info=json.loads(f.with_suffix(".json").read_bytes())
            for b,(t,s)in info["used"].items():
                assert (t==4096 if b=="fixed"else b=="time" and s<=12 and t%256==0)
                clocks.append(dict(study=folder,key=f.stem,budget=b,seed=info["seed"],
                    draw=info["draw"],parameters=info["parameters"],steps=t,seconds=s,
                    init=info["init"],setup=info["setup"],limit=info["limit"]))
        gaussian.save(root/(folder+".csv"),output)
    assert len(clocks)==84
    for seed in SEEDS:assert len({t["draw"]for t in clocks if t["seed"]==seed})==1
    gaussian.save(root/"budget.csv",clocks)


def run(root,old):
    assert old.name=="CoReNO-H29" and root!=old
    root.mkdir(exist_ok=True,parents=True)
    for name in ("layouts.json","tracks.json"):
        src=Path(__file__).parent/"development"/name
        dst=root/name
        if dst.exists():assert dst.read_bytes()==src.read_bytes()
        else:shutil.copyfile(src,dst)
    generate(root)
    data.history(old,root/"history.npz")
    gaussian.run(root,root/"layouts.json")
    for seed in SEEDS:
        arms=[("Regress",label)for label in (FIRST if seed==SEEDS[0]else REPEAT)]
        arms+=[(model,"fixed")for model in OTHER]
        train.run(root,root/"fits",arms,seed=seed,cap=12.)
    multiview.run(root,root/"shared",styles=("Shared","Units"),seeds=SEEDS)
    router.run(root,root/"route.csv")
    join(root)


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]))
