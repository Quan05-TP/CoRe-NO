"""Seal H3 forecast and timing records and compare before reporting."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from chronos import report
from evolve import panel, review, net
from . import predict as p, fit, common, bank, diagnostics


def freeze(raw,public,root,models):
    with TemporaryDirectory() as d:
        panel.export(raw,Path(d))
        if panel.sha(Path(d)/"manifest.json") != panel.sha(public/"manifest.json"):
            raise ValueError("public inputs changed")
    timing, variance = {}, {}
    count = 0
    for t in panel.TASKS:
        pins = panel.fetch(public,t)[-1]
        for a in p.ARMS:
            for i in panel.SEEDS:
                key = f"{t}.{a}.{i}"
                path = root/"timing"/(key+".json")
                meta = json.loads(path.read_bytes())
                timing[key] = panel.sha(path)
                if (meta["task"],meta["arm"],meta["seed"],meta["inputs"])!=(t,a,i,pins):
                    raise ValueError("input receipt "+key)
                if meta["prediction_sha256"]!=panel.sha(root/"pred"/(key+".npz")):
                    raise ValueError("prediction receipt "+key)
                if a in fit.EXTRA+common.NAMES+tuple(p.BANK):
                    variance[key] = panel.sha(root/"var"/(key+".npz"))
                    if variance[key]!=meta["variance_sha256"]:
                        raise ValueError("variance receipt "+key)
                if a in p.CPU:
                    if meta["budget"]!="cpu" or not meta["deterministic"]:
                        raise ValueError(key)
                    if a in p.BANK and meta["code"]!=panel.sha(bank.__file__):
                        raise ValueError("law bank hash")
                else:
                    _,model = p.verify_model(models,t,a,i,pins)
                    if (model["sha256"]!=meta["sha256"] or model["seconds"]!=meta["seconds"]
                            or meta["bank_sha256"]!=panel.sha(bank.__file__)):
                        raise ValueError("changed model "+key)
                    count += 1
    if count!=480 or len(timing)!=864 or len(variance)!=336:
        raise ValueError("incomplete matrix")
    signature = review.freeze(raw,root,panel.TASKS,p.ARMS)
    payload = dict(prediction_seal=signature,variance=variance,timing=timing,
                   public=panel.sha(public/"manifest.json"),scoring=panel.sha(__file__))
    packet = json.dumps(payload,sort_keys=True,indent=2).encode()
    path = root/"lock.json"
    if not path.exists():
        with path.open("xb") as f:
            f.write(packet)
    if path.read_bytes()!=packet:
        raise ValueError("changed locked material")
    return panel.sha(path)


def score(raw,root):
    signature = panel.sha(root/"seal.json")
    stamp,receipt,groups,values = review._score(raw,root,panel.TASKS,p.ARMS,panel.SEEDS,signature)
    prior = [a for a in p.CPU if a not in p.BANK]
    controls = {
        "Observer":dict(matched=list(common.CONTROLS),initial=["Trace"]),
        "Filter":dict(matched=list(net.ARMS),initial=["Transport"]),
        "Trace":dict(matched=prior,initial=["Transport"])}
    for arm,v in controls.items():
        v.update(review._choices(sorted(p.ARMS),arm,p.REFERENCES))
        v["previous_cpu"] = prior
        v["strongest_neural"] = list(net.ARMS+common.CONTROLS)
    rows = review._rows(stamp,groups,values,controls,10000)
    compact = []
    for arm,v in controls.items():
        review._write(root,stamp,receipt,arm,v["external"],rows[arm],10000)
        compact.extend(r for r in rows[arm] if r["metric"] in ("errors","change") and
                       r["comparison"] in ("matched","initial","external","all_controls",
                                            "previous_cpu","strongest_neural"))
    if not (root/"endpoints.csv").exists():
        report._csv(root/"endpoints.csv",compact)
    diagnostics.diagnose(raw,root)
    print("scored",len(receipt["scores"]),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw","public","root","models"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--digest")
    args = parser.parse_args()
    pin = freeze(args.raw,args.public,args.root,args.models)
    print(pin,flush=True)
    if args.digest:
        if pin!=args.digest:
            raise ValueError("wrong lock digest")
        score(args.raw,args.root)
