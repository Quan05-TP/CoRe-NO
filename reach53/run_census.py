"""Two-node one-command-per-node runner with three explicit custody barriers.

Run from repository root. See CENSUS_RUN.md. Uses no remote client, no
credentials, and requires a unique shared run directory for each experiment.
"""
import argparse
import concurrent.futures as futures
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PHASES = ("curate", "orders", "predict", "score", "controls", "extended")
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Job:
    folder: str
    name: str
    module: str
    args: tuple
    gpu: str = ""

    @property
    def log(self):
        return Path(self.folder) / (self.name + ".log")

    @property
    def command(self):
        return [sys.executable, "-Bu", "-m", "reach53." + self.module, *map(str, self.args)]


def chain(mode, i, gpu, pins):
    flags = tuple(pins[:2])
    def job(folder, module, *args):
        return Job(folder, f"lane{i}", module, args, gpu)
    if mode == "curate":
        yield job("aperture53a", "run_census", "_source", i)
        yield job("forge53a", "frontier_source", "forge53a", i, "aperture53a")
        yield job("src55a", "disjoint_source", "src55a", i)
        yield job("medium55a", "medium_source", "medium55a", i, "src55a")
        yield job("field55a", "census_data", "simulate", "field55a", i, "medium55a")
    elif mode == "orders":
        for folder, module in (("reader55a", "census_fit"), ("control55a", "census_controls"),
                               ("census55a", "census"), ("value55a", "census_train")):
            yield job(folder, module, folder, i, ".")
        yield job("orders55a", "census_study", "orders", i, ".", pins[0])
    elif mode == "predict":
        yield job("fore55a", "census_study", "reader", i, ".", *flags)
    elif mode == "score":
        yield job("reduce55a", "census_study", "reduce", i, ".", *pins[:3])
        yield job("risk55a", "census_study", "stats", i, ".", *pins[:3])
        yield job("span55a", "census_audit", i, ".", *pins[:3])
        yield job("effects55a", "census_effects", i, ".", *pins[:3])
    elif mode == "controls":
        yield job("spatial55a", "census_spatial", "spatial55a", i, ".")
        yield job("matrix55a", "census_supplement", "forecast", i, ".", *flags)
    elif mode == "extended":
        yield job("extended55a", "census_supplement", "score", i, ".", *pins[:4])
    else:
        raise ValueError(mode)


def auxiliary(mode, rank, pins, history):
    if mode == "curate":
        i = rank
        yield [Job("field55a", "retrieve" + str(i), "census_data",
                   ("retrieve", "field55a", i, history / "public", history / "private"))]
    elif mode == "predict":
        for i in range(3*rank, 3*rank+3):
            yield [Job("fore55a", "linear" + str(i), "census_study", ("reference", i, ".", *pins[:2]))]


def finish(mode, pins, history):
    if mode == "curate":
        yield Job("split55a", "split", "census_data",
                  ("split", "field55a", history / "previous", history / "split53a",
                   history / "split54a", history / "public", history / "private",
                   "pilot55a", "extra55a", "answer55a", "split55a"))
    elif mode == "orders":
        yield Job("orders55a", "lock", "census_study", ("orders", "lock", ".", pins[0]))
    elif mode == "predict":
        yield Job("fore55a", "seal", "census_study", ("seal", 0, ".", *pins[:2]))
    elif mode == "score":
        yield Job("brief55a", "report", "census_study", ("report", 0, ".", *pins[:3]))
        yield Job("span55a", "collect", "census_audit", ("collect", ".", *pins[:3]), "0")
        yield Job("effects55a", "collect", "census_effects", ("collect", ".", *pins[:3]), "0")
    elif mode == "controls":
        yield Job("matrix55a", "seal", "census_supplement", ("seal", 0, ".", *pins[:2]))


CHECKS = {"curate": (), "orders": (0,), "predict": (0, 1), "score": (0, 1, 2),
          "controls": (0, 1), "extended": (0, 1, 2, 3)}
PINS = ("split55a/manifest.json", "orders55a/locked.json", "fore55a/sealed.json",
        "matrix55a/supplement.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(home, mode, pins):
    for k in CHECKS[mode]:
        if not pins[k] or pins[k] != digest(home / PINS[k]):
            raise ValueError("Missing or different published commitment for " + PINS[k])
    if mode != "curate" and not json.loads((home / PINS[0]).read_bytes())["eligible"]:
        raise ValueError("Failed cohort audit")
    if mode == "extended" and not (home / "brief55a/decision.json").is_file():
        raise FileNotFoundError("Complete original scoring first")


def execute(home, tasks):
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    for job in tasks:
        log = home / job.log
        log.parent.mkdir(parents=True, exist_ok=True)
        if job.folder in ("reader55a", "control55a", "census55a", "spatial55a"):
            (log.parent / "fit").mkdir(exist_ok=True)
        env["CUDA_VISIBLE_DEVICES"] = job.gpu
        print(time.strftime("%FT%T"), job.log, flush=True)
        with log.open("xb") as stream:
            subprocess.run(job.command, env=env, cwd=home, check=True, stdout=stream,
                           stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def launch(mode, home, rank, pins, history, dry, devices):
    if len(devices) != 4 or len(set(devices)) != 4 or any(not s.isdigit() for s in devices):
        raise ValueError("Four distinct authorized devices required per rank")
    plan = [list(chain(mode, 4*rank+i, device, pins)) for i, device in enumerate(devices)]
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
    marker = home / f"{mode}-rank{rank}"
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
        other = home / f"{mode}-rank1"
        until = time.monotonic() + 24*3600
        while not other.with_suffix(".done").exists():
            if other.with_suffix(".failed").exists() or time.monotonic() > until:
                raise RuntimeError("Check rank 1 logs")
            time.sleep(3)
        partner = json.loads(other.with_suffix(".started").read_bytes())
        assert tuple(partner["pins"]) == pins
        execute(home, tail)
        for filename in (*PINS, "brief55a/decision.json", "span55a/summary.json", "effects55a/audit.json"):
            if (home / filename).is_file():
                print(digest(home / filename), filename, flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "_source":
        from .aperture_source import materialize
        from .budget import configure
        import torch
        configure()
        assert torch.cuda.device_count() == 1 and "A800" in torch.cuda.get_device_name()
        slot = int(sys.argv[2])
        for stage in (0, 1):
            materialize(Path("aperture53a/source"), slot, stage)
        print("end", slot, flush=True)
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("root", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    for name in ("split", "lock", "seal", "supplement"):
        parser.add_argument("--" + name)
    a = parser.parse_args()
    if a.phase == "curate" and not a.history:
        parser.error("Provide --history with the audit ledgers")
    pins = (a.split, a.lock, a.seal, a.supplement)
    launch(a.phase, a.root.resolve(), a.rank, pins, a.history.resolve() if a.history else None,
           a.dry_run, a.devices.split(","))


if __name__ == "__main__":
    main()
