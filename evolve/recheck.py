"""Verify the returned Evolve and Chronos archives, without extracting them.

Run python -m evolve.recheck ARCHIVE_DIRECTORY from research423. The default
compares the checked CSV bytes and receipts with the published copies. Use
--publish only to create missing copies. Existing files are never replaced.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
from zipfile import ZipFile


DEVICE = "NVIDIA A800 80GB PCIe"
BASE = Path(__file__).resolve().parent.parent
SUITES = {"evolve":("steps","time"), "chronos":("one","small","three","order")}


def check(ok, name):
    if not ok:
        raise ValueError(name)


def sha(b):
    return sha256(b).hexdigest()


def rows(b):
    return list(csv.DictReader(StringIO(b.decode("utf8"))))


def check_rows(detail, summary):
    for row in detail+summary:
        if row.get("defined")=="False":
            continue
        ratio = float(row["ratio"])
        gain = float(row["gain_pct"])
        check(math.isclose(gain,100*(1-ratio),abs_tol=1.e-10),"gain")
        stable = int(row["seed_wins"])==8 and all(
            float(row[k+"_hi95"])<1 for k in ("main","block","crossed"))
        check(str(stable)==row["stable"],"stability rule")
        if row["task"]!="all":
            expected = float(row["error"])/float(row["control_error"])
        else:
            selected = [r for r in detail if r["task"]!="RBv" and
                        (r["metric"],r["comparison"])==(row["metric"],row["comparison"])]
            check(len(selected)==3 and {r["task"] for r in selected}=={"Acoustic","CFD","RB"},
                  "macro inventory")
            expected = sum(float(r["ratio"]) for r in selected)/3
        check(math.isclose(ratio,expected,abs_tol=1.e-12),"error ratio")


def jobs(z, evolve):
    keys = set()
    for slot in range(8):
        log = z.read(f"out/slot-{slot}.log").decode().splitlines()
        check(log[-1]==f"complete {slot}","slot completion")
        started, done = [], []
        for line in log:
            if line.startswith(("start ","done ")):
                action, suite, *args = line.split()
                if evolve:
                    task,seed,arm = args[:3]
                else:
                    task,arm,seed = args[0].split(".")
                (started if action=="start" else done).append((suite,task,arm,int(seed)))
        check(started==done and len(done)==(30 if evolve else 48),"slot jobs")
        keys.update(done)
    return keys


def collect(z, study):
    evolve = study=="evolve"
    check(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),"zip integrity")
    matrix = z.read("out/matrix.json" if evolve else "out/digests.json")
    log = z.read("out/seal.log" if evolve else "out/frozen.log")
    check(log.decode().strip().splitlines()[-1]==sha(matrix),"matrix pin")
    pins = json.loads(matrix)
    check(set(pins)==set(SUITES[study]),"suite names")
    finished = jobs(z,evolve)
    models = ("Wave","Set","UNet","ConvGRU","FNO") if evolve else ("UNet","ConvGRU","FNO","MLP")
    tasks = ["Acoustic","CFD","RB"] if evolve else ["Acoustic","CFD","RB","RBv"]
    trained = set()
    tables, suites = {}, {}
    for suite in SUITES[study]:
        root = "out/"+suite+"/"
        raw = z.read(root+"seal.json")
        seal = json.loads(raw)
        scored = json.loads(z.read(root+"scored.json"))
        check(sha(raw)==pins[suite]==scored["seal"],"seal "+suite)
        arms = seal["arms"]
        check(len(arms)==(23 if evolve else 3 if suite=="order" else 15) and
              seal["tasks"]==tasks and seal["seeds"]==list(range(8)),"matrix axes")
        names = {f"{t}.{a}.{s}.npz" for t,a,s in product(tasks,arms,range(8))}
        check(names==set(seal["predictions"])==set(scored["scores"]),"receipt inventory")
        devices = 0
        steps = {}
        for name in sorted(names):
            t,a,s,_ = name.split(".")
            pin = seal["predictions"][name]
            if not evolve:
                check(sha(z.read(root+"pred/"+name))==pin,"prediction "+name)
                check(sha(z.read(root+"scores/"+name))==scored["scores"][name],"score "+name)
            if suite=="order" and a=="Transfer":
                check(pin==pins_three[name],"order reference")
                continue
            rec = json.loads(z.read(root+"timing/"+name[:-3]+"json"))
            check(rec["prediction_sha256"]==pin,"timing pin "+name)
            if a in models or (evolve and a in ("Reverse","Persist")):
                device = rec["device"] if evolve else rec["device_info"]["name"]
                check(device==DEVICE and rec["seed"]==int(s) and rec["task"]==t,"GPU receipt "+name)
                devices += 1
                if a in models:
                    trained.add((suite,t,a,int(s)))
                    steps.setdefault(a,[]).append(rec["steps"])
                    if suite=="time":
                        check(0<rec["seconds"]<=rec["cap_seconds"]==4.,"training cap")
                    else:
                        check(rec["steps"]==512,"updates")
        if suite=="three":
            pins_three = seal["predictions"]
        primaries = ("Wave","Shrink","Modes") if evolve else ("Transfer",)
        for primary in primaries:
            sub = "report/"+(primary+"/" if evolve else "")
            audit = json.loads(z.read(root+sub+"audit.json"))
            check(audit["scores"]==scored["scores"] and audit["primary"]==primary
                  and audit["draws"]==10000 and audit["arms"]==arms,"report receipt")
            group = {}
            for table in ("detail","summary","fixed"):
                filename = table+".csv"
                data = z.read(root+sub+filename)
                check(sha(data)==audit["outputs"][filename],"table pin "+filename)
                group[table] = rows(data)
                tables[suite+"/"+(sub if evolve else "")+filename] = data
            check_rows(group["detail"],group["summary"])
            fixed = group["fixed"]
            check_rows([r for r in fixed if r["task"]!="all"],[r for r in fixed if r["task"]=="all"])
        if suite=="three":
            for name in ("paired_one.csv","paired_small.csv"):
                b = z.read(root+"report/"+name)
                check_rows([r for r in rows(b) if r["task"]!="all"],[r for r in rows(b) if r["task"]=="all"])
                tables[suite+"/"+name] = b
        suites[suite] = dict(seal=pins[suite],predictions=len(names),device_records=devices,
                             updates={a:[min(v),max(v)] for a,v in steps.items()})
    check(finished==trained and len(trained)==(240 if evolve else 384),"unique jobs")
    return tables,dict(suites=suites,device=DEVICE,slots=8,fits=len(trained),
                       matrix_sha256=sha(matrix),arrays_in_archive=not evolve,
                       tables={k:sha(v) for k,v in tables.items()})


def recheck(folder, publish=False):
    for study, name in (("evolve","evolve-A800.zip"),("chronos","chronos512-A800.zip")):
        path = folder/name
        with ZipFile(path) as z:
            tables, receipt = collect(z,study)
        receipt["archive_sha256"] = sha(path.read_bytes())
        tables["receipt.json"] = (json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode()
        for relative, data in tables.items():
            dest = BASE/study/"results"/"a800"/relative
            if publish and not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open("xb") as stream:
                    stream.write(data)
            check(dest.read_bytes()==data,"published copy "+relative)
        print(study,receipt["fits"],"fits verified across eight worker slots")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--publish",action="store_true")
    args = parser.parse_args()
    recheck(args.folder,args.publish)
