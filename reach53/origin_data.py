"""Curator for a fresh waveguide, smoke, convection and stress follow-up."""
from dataclasses import replace
import itertools
import sys
from pathlib import Path
from . import archive as ar
from . import census_data as c, horizon_data as h, lineage
from .horizon_split import split, identity
from .horizon_thermal import run

PRIOR = "678979766f049fe59be65f82d48501b632763ba7909b95007aa735d6e005fc40"
PANELS = ("Maze", "Plume", "Rolls", "Elastic")
COUNTS = (100, 160, 48, 5)
WINDOWS = (2700, 2400, 3456, 180)
UNITS = (100, 20, 24, 5)
PLUMES = c.PLUMES
SAMPLES = tuple(itertools.product((42600, 68900, 100600, 146200, 194100, 213600),
                                  (.876, 1.429, 2.241, 3.961), range(2)))
START = (31720221, 1969)
PATH_HASH = "3c2ae977ce6cb6a103328cb2e6ad3fb7fc523b0c6383716a1eee83adf04ddcfe"


def inventory():
    from . import path_data as earlier
    prior = list(c.inventory())
    f = next(u for u in prior if u.panel == "Maze")
    yield replace(f, pos=5, url=f.url.replace("_chunk_10.", "_chunk_5."))
    yield from (u for u in prior if u.panel == "Plume")
    yield from (u for u in earlier.inventory() if u.panel == "Elastic")


def work(f):
    if f.panel == "Plume":
        for j in range(8):
            yield 8*f.pos+j, 8+j, f.pos
    elif f.panel == "Elastic":
        yield f.pos, 1, f.pos
    else:
        yield from h.work(f)


def guard(home, public, private):
    old, _, _ = c.historical(public, private)
    assert len(set(PLUMES)) == 20
    assert ar.stamp(home / "split56a" / "manifest.json") == PATH_HASH
    manifest = home / "split55a" / "manifest.json"
    assert ar.stamp(manifest) == PRIOR
    for p, m in ar.get(manifest)["panels"].items():
        path = home / "split55a" / (p + "Sources.json")
        assert ar.stamp(path) == m["provenance"]
        if p in lineage.BY_NAME:
            old.update(lineage.identity(r["info"]) for r in ar.get(path))
    for f in inventory():
        if f.panel in lineage.BY_NAME:
            assert all(lineage.identity(dict(url=f.url, row=j)) not in old for _, j, _ in work(f))


def partition(home, previous, public, private):
    assert ar.stamp(home / "split53a" / "manifest.json") == lineage.H53
    guard(home, public, private)

    def extend(seen, items, blocks, sources):
        c.extend(home / "split54a", public, private)(seen, items, blocks, sources)
        for label, folder in (("census", "split55a"), ("path", "split56a")):
            for p, m in ar.get(home / folder / "manifest.json")["panels"].items():
                f = home / folder / (p + "Sources.json")
                assert ar.stamp(f) == m["provenance"]
                for row in ar.get(f):
                    q = row["info"]
                    seen.add(q["initial"])
                    blocks.add(q["block"])
                    items.add(identity(q, True))
                sources[label + "/" + p] = dict(sha=ar.stamp(f), records=m["records"])
    split(home / "field57a", previous, home / "pilot57a", home / "extra57a", home / "answer57a",
          home / "split57a", survey=(PANELS, COUNTS, UNITS, WINDOWS, SAMPLES, inventory, work),
          past=home / "split53a", start=START, audit_extension=extend)


if __name__ == "__main__":
    mode, root, *args = sys.argv[1:]
    base = Path(root)
    if mode == "simulate":
        run(base / "field57a", int(args[0]), base / "medium55a", SAMPLES, START)
    elif mode == "retrieve":
        guard(base, *map(Path, args[1:]))
        h.download(base / "field57a", int(args[0]), inventory, work)
    elif mode == "split":
        partition(base, *map(Path, args))
    else:
        raise ValueError(mode)
