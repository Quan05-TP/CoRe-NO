"""Reallocate the same number of training views across thermal priors."""
import torch,sys,json
from pathlib import Path
from . import archive,local,pilot
from ..h18 import bench


def compare(root,seconds,seeds,arms):
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in ("Thermal1Now","Twelve"):
            dev=archive.load(root,name)
            variants=(None,"pulse_regular","pulse")
            for j,seed in enumerate(seeds):
                for arm in arms:
                    baseline=None
                    for label in variants[j:]+variants[:j]:
                        data=local.mini(root,name,replacement=label)
                        count=[len(a)for a,b in data["fit"]]
                        if baseline is not None:assert baseline==count
                        baseline=count
                        m,rec,early=local.train(data,name,arm,seconds,seed)
                        result={k:pilot.score(m,*v)for k,v in dev.items()}
                        if early is None:raise ValueError("no common checkpoint")
                        m.load_state_dict(early,strict=True)
                        checks={k:bench.alignment.quality(m,*v)for k,v in dev.items()}
                        selected=min(rec["checks"],key=lambda row:row[2])
                        print(json.dumps(dict(plan=name,mode="both",seed=seed,variant=label or "moving",
                            model=arm+"/"+(label or "moving"),panels=result,dev=rec["dev"],
                            chosen=rec["chosen"],steps=rec["steps"],early=checks,
                            new=selected[3][-6:],count=count,cost=rec["funding"])),flush=True)
                        del m,data,early


if __name__=="__main__":
    compare(Path(sys.argv[1]),float(sys.argv[2]),list(map(int,sys.argv[3].split(","))),sys.argv[4:])
