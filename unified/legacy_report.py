"""Aggregate development runs, keeping a separate simultaneous family per run."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import panels,stats,study


def main(parent):
    root=Path(parent)
    for d,domain in (("histlegacy",panels.OLD),("branch",panels.OLD),("jointall",panels.OLD+study.NEW)):
        base=root/d
        with TemporaryDirectory() as stage:
            dest=Path(stage)
            records=sorted((base/"val").glob("*.*.*.json"))
            arms=sorted({f.name.split(".")[1] for f in records})
            if len(arms)!=14:
                raise ValueError("expected 14 approaches")
            for task in domain:
                cache=root/("historical" if task in panels.OLD else "ctx")
                val=panels.read(cache,task,"val")
                pin=panels.panel(cache,task,"val")
                for arm in arms:
                    for seed in study.SEEDS:
                        name=f"{task}.{arm}.{seed}.json"
                        raw=(base/"val"/name).read_bytes()
                        r=json.loads(raw)
                        if r["panel"]!=pin:
                            raise ValueError("validation panel changed")
                        r["groups"]=val["group"].tolist()
                        r["original"]=hashlib.sha256(raw).hexdigest()
                        (dest/name).write_text(json.dumps(r,allow_nan=False))
            stats.report(dest,base/"review",list(domain),arms,list(study.SEEDS),primary="Transport")
            print(d,len(records),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parent",type=Path)
    main(**vars(parser.parse_args()))
