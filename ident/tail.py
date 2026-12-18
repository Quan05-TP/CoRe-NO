"""Claim supplementary tasks atomically across one or more four-GPU hosts."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from . import crossfield, panels, response, runner, zero


@contextmanager
def claim(folder, key, slot):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder/(key+".claim")
    try:
        f = path.open("x")
    except FileExistsError:
        yield False
        return
    with f:
        print(slot, file=f, flush=True)
    print("claim", key, slot, flush=True)
    yield True
    with (folder/(key+".done")).open("x") as f:
        print(slot, file=f, flush=True)


def jobs():
    for seed in range(len(runner.SEEDS)):
        for layout in ("sparse", "dense"):
            yield "A", layout, seed, None
            yield "B", layout, seed, None
    for task in crossfield.TASKS:
        for layout in ("sparse", "dense"):
            for seed in range(len(runner.SEEDS)):
                yield "X", layout, seed, task


def run(base, slot):
    for group, layout, j, task in jobs():
        key = f"{group}.{layout}.{j}.{task or 'all'}"
        with claim(base/"dispatch", key, slot) as acquired:
            if not acquired:
                continue
            a = SimpleNamespace(device="cuda", budget=90., steps=2048, batch=64, split="test",
                                slot=j, out=base/("id"+group+layout), layout=layout)
            if group == "B":
                a.cache, a.pure = base/"idData", base/"pure"
                a.families = tuple(zero.transfer.FOLDS)
                a.arms = ("Adaptive",) + response.ARMS[1:]
                zero.work(a)
            else:
                a.cache = base/("cross" if task else "idData")/layout
                a.tasks = (task,) if task else panels.TASKS
                a.arms = (runner.BASE + response.ARMS if task else ()) + ("Adaptive",)
                runner.work(a)
    print("worker finished", slot, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--slot", type=int, required=True, choices=range(8))
    run(**vars(p.parse_args()))
