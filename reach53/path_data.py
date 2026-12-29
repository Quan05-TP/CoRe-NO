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
PLUMES = (445736, 453545, 509678, 516176, 585698, 588519, 597735, 597961, 62091, 666697,
          766253, 772345, 788827, 792279, 796033, 857142, 857566, 875047, 901548, 946291)
SAMPLES = tuple(itertools.product((41900, 69600, 98500, 144400, 191700, 219500),
                                  (.823, 1.372, 2.113, 3.827), range(2)))
START = (27309971, 1811)
STRESS = (("AH", 2, 352321536, 58720256), ("transtochaos_EIT_L", 4, 687865856, 100663296),
          ("transtononchaos_EIT_L", 3, 528482304, 83886080), ("transtochaos_EIT_SAR", 3, 528482304, 83886080),
          ("transtononchaos_EIT_SAR", 4, 687865856, 100663296))


def inventory():
    prior = list(c.inventory())
    f = next(u for u in prior if u.panel == "Maze")
    yield replace(f, pos=11, url=f.url.replace("_chunk_10.", "_chunk_11."))
    for i, s in enumerate(PLUMES):
        base = h.BASE + "pdearena/NavierStokes-2D/resolve/cd99556a883a20acb9102c1f4bfdfae66ae33495/"
        yield h.File("Plume", i, base + f"NavierStokes2D_valid_{s}_0.50000.h5", "valid/u",
                     25, 14, 5, 128, 128, 5384, 137685784, "<f8")
    f = next(u for u in prior if u.panel == "Elastic")
    for i, (tag, count, size, address) in enumerate(STRESS):
        url = f.url.replace("/train/", "/test/").replace("_EIT.hdf5", "_" + tag + ".hdf5")
        yield replace(f, pos=i, url=url, rows=count, nt=20, offset=address, size=size)


def work(f):
    if f.panel == "Plume":
        for j in range(8):
            yield 8*f.pos+j, 16+j, f.pos
    elif f.panel == "Elastic":
        yield f.pos, 0, f.pos
    else:
        yield from h.work(f)


def guard(home, public, private):
    old, _, _ = c.historical(public, private)
    assert not set(PLUMES) & set(c.PLUMES)
    assert len(set(PLUMES)) == 20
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
        for p, m in ar.get(home / "split55a" / "manifest.json")["panels"].items():
            f = home / "split55a" / (p + "Sources.json")
            assert ar.stamp(f) == m["provenance"]
            for row in ar.get(f):
                q = row["info"]
                seen.add(q["initial"])
                blocks.add(q["block"])
                items.add(identity(q, True))
            sources["census/" + p] = dict(sha=ar.stamp(f), records=m["records"])
    split(home / "field56a", previous, home / "pilot56a", home / "extra56a", home / "answer56a",
          home / "split56a", survey=(PANELS, COUNTS, UNITS, WINDOWS, SAMPLES, inventory, work),
          past=home / "split53a", start=START, audit_extension=extend)


if __name__ == "__main__":
    mode, root, *args = sys.argv[1:]
    base = Path(root)
    if mode == "simulate":
        run(base / "field56a", int(args[0]), base / "medium55a", SAMPLES, START)
    elif mode == "retrieve":
        guard(base, *map(Path, args[1:]))
        h.download(base / "field56a", int(args[0]), inventory, work)
    elif mode == "split":
        partition(base, *map(Path, args))
    else:
        raise ValueError(mode)
