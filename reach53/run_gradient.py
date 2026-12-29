"""Staged Gradient replication under a completed Transfer root. See TRANSPORT_RUN.md."""
import argparse
import concurrent.futures as futures
import json
from pathlib import Path
import sys
import time
from .run_census import ROOT, Job, digest, execute

PHASES = ("curate", "orders", "predict", "score")

def chain(mode, i, gpu, pins):
    flags = tuple(pins[:2])
    def job(folder, module, *args):
        return Job(folder, f"lane{i}", module, args, gpu)
    if mode == "curate":
        yield job("field59a", "gradient_data", "simulate", ".", i)
    elif mode == "orders":
        yield job("reader59a", "gradient", "reader59a", i, ".")
        yield job("value59a", "gradient_train", "value59a", i, ".")
        yield job("orders59a", "gradient_study", "orders", i, ".", pins[0])
    elif mode == "predict":
        yield job("fore59a", "gradient_study", "reader", i, ".", *flags)
    elif mode == "score":
        yield job("reduce59a", "gradient_study", "reduce", i, ".", *pins[:3])
        yield job("risk59a", "gradient_study", "stats", i, ".", *pins[:3])
        yield job("span59a", "gradient_audit", i, ".", *pins[:3])
        yield job("effects59a", "gradient_effects", i, ".", *pins[:3])
    else:
        raise ValueError(mode)


def auxiliary(mode, rank, pins, history):
    if mode == "curate":
        i = rank
        for kind in ("classic", "retrieve"):
            yield [Job("field59a", kind + str(i), "gradient_data", (kind, ".", i))]
    elif mode == "predict":
        for i in range(4*rank, min(7, 4*rank+4)):
            yield [Job("fore59a", "linear" + str(i), "gradient_study", ("reference", i, ".", *pins[:2]))]


def finish(mode, pins, history):
    if mode == "curate":
        yield Job("split59a", "split", "gradient_data",
                  ("split", ".", history / "previous", history / "public", history / "private"))
    elif mode == "orders":
        yield Job("orders59a", "lock", "gradient_study", ("orders", "lock", ".", pins[0]))
    elif mode == "predict":
        yield Job("fore59a", "seal", "gradient_study", ("seal", 0, ".", *pins[:2]))
    elif mode == "score":
        yield Job("brief59a", "report", "gradient_study", ("report", 0, ".", *pins[:3]))
        yield Job("span59a", "collect", "gradient_audit", ("collect", ".", *pins[:3]), "0")
        yield Job("effects59a", "collect", "gradient_effects", ("collect", ".", *pins[:3]), "0")


CHECKS = {"curate": (), "orders": (0,), "predict": (0, 1), "score": (0, 1, 2)}
PINS = ("split59a/manifest.json", "orders59a/locked.json", "fore59a/sealed.json")


def verify(home, mode, pins):
    for k in CHECKS[mode]:
        if not pins[k] or pins[k] != digest(home / PINS[k]):
            raise ValueError("Missing or different published commitment for " + PINS[k])
    if mode != "curate" and not json.loads((home / PINS[0]).read_bytes())["eligible"]:
        raise ValueError("Failed cohort audit")
    if mode == "curate":
        required = ("split53a", "split54a", "split55a", "medium55a", "src55a",
                    "census55a", "reader55a", "control55a", "spatial55a", "reader56a", "split56a",
                    "reader57a", "split57a", "split58a")
        for folder in required:
            if not (home / folder).is_dir():
                raise FileNotFoundError(home / folder)


def launch(mode, home, rank, pins, history, dry, devices):
    if len(devices) != 4 or len(set(devices)) != 4 or any(not s.isdigit() for s in devices):
        raise ValueError("Four distinct authorized devices required per rank")
    plan = [list(chain(mode, 4*rank+i, device, pins)) for i, device in enumerate(devices)]
    plan = [jobs for jobs in plan if jobs]
    plan.extend(auxiliary(mode, rank, pins, history))
    tail = list(finish(mode, pins, history)) if rank == 0 else []
    if mode == "score" and rank == 0:
        tail = [Job(t.folder, t.name, t.module, t.args, devices[0] if t.gpu else "") for t in tail]
    if dry:
        for part in plan + [tail]:
            for j in part:
                print(j.log, j.gpu or "cpu", *j.command)
        return
    if sys.platform != "linux" or not __debug__:
        raise RuntimeError("Use Linux with assertions enabled")
    home.mkdir(parents=True, exist_ok=True)
    verify(home, mode, pins)
    marker = home / f"gradient59-{mode}-rank{rank}"
    with marker.with_suffix(".started").open("x") as f:
        f.write(json.dumps(dict(rank=rank, phase=mode, pins=pins, devices=devices)))
    try:
        with futures.ThreadPoolExecutor(len(plan)) as pool:
            tasks = [pool.submit(execute, home, group) for group in plan]
            for done in futures.as_completed(tasks):
                done.result()
    except BaseException:
        marker.with_suffix(".failed").touch(exist_ok=False)
        raise
    marker.with_suffix(".done").touch(exist_ok=False)
    if rank == 0:
        other = home / f"gradient59-{mode}-rank1"
        until = time.monotonic() + 24*3600
        while not other.with_suffix(".done").exists():
            if other.with_suffix(".failed").exists() or time.monotonic() > until:
                raise RuntimeError("Check rank 1 logs")
            time.sleep(3)
        partner = json.loads(other.with_suffix(".started").read_bytes())
        assert tuple(partner["pins"]) == pins
        execute(home, tail)
        for filename in (*PINS, "brief59a/decision.json", "span59a/summary.json", "effects59a/audit.json"):
            if (home / filename).is_file():
                print(digest(home / filename), filename, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("root", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    for name in ("split", "lock", "seal"):
        parser.add_argument("--" + name)
    a = parser.parse_args()
    if a.phase == "curate" and not a.history:
        parser.error("Provide --history with the audit ledgers")
    pins = (a.split, a.lock, a.seal)
    launch(a.phase, a.root.resolve(), a.rank, pins, a.history.resolve() if a.history else None,
           a.dry_run, a.devices.split(","))


if __name__ == "__main__":
    main()
