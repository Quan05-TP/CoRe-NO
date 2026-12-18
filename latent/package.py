"""Bundle compact results and integrity records. Do not transfer model or data files."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from chronos import report
from evolve import panel
from . import predict


def package(base):
    root = base/"result"
    pin = json.loads((root/"lock.json").read_bytes())
    gpu, cpu = [], []
    for key,sha in sorted(pin["timing"].items()):
        path = root/"timing"/(key+".json")
        if panel.sha(path)!=sha:
            raise ValueError("timing ledger "+key)
        m = json.loads(path.read_bytes())
        if m["arm"] in predict.CPU:
            if m["seed"]==0:
                cpu.append(dict(task=m["task"],arm=m["arm"],seconds=m.get("seconds"),
                                inference=m.get("inference"),entropy=m.get("entropy"),
                                trace_rmse=m.get("trace_rmse")))
        else:
            gpu.append({k:m[k] for k in ("task","arm","seed","steps","seconds",
                        "attempted_seconds","best_step","params","sha256","query_wall",
                        "preparation_seconds","validation_seconds","wall_seconds","device","torch")})
    if len(gpu)!=480 or len(cpu)!=48:
        raise ValueError("incomplete compute accounting")
    for name,rows in (("compute.csv",gpu),("cpu.csv",cpu)):
        if not (root/name).exists():
            report._csv(root/name,rows)
    files = [root/n for n in ("lock.json","seal.json","scored.json","diagnostics.json")]
    files.extend(sorted(root.rglob("*.csv")))
    files.extend(sorted(root.glob("report/*/audit.json")))
    target = base/"tables.zip"
    with ZipFile(target,"x",compression=ZIP_DEFLATED) as z:
        for path in files:
            z.write(path,path.relative_to(root))
        z.write(base/"public"/"manifest.json","public.json")
    print(panel.sha(target),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    package(p.parse_args().base)
