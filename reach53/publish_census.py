"""Hash-check small result artifacts without importing the training stack."""
from pathlib import Path
import argparse
from .publish_sealed import digest, read


def check(source, out, receipt, *, audit=None, effects=None, extended=None):
    copies = {}

    def keep(f, expected, name=None):
        assert f.is_file() and not f.is_symlink() and digest(f) == expected, f
        key = name or f.name
        assert key not in copies
        copies[key] = f
        if f.suffix == ".json":
            return read(f, expected)

    def proof(folder, name, expected):
        return keep(source / (folder + "55a") / name, expected, "proof/" + name)

    def sets(folder, certificate, supplementary=False):
        assert len(certificate) == 8
        for i, h in enumerate(certificate):
            tick = ("time", "fixed")[i // 4]
            tag = ("gap14", "all", "gap4", "gap8")[i % 4]
            home = source / folder / str(i)
            dest = ("supplement/" if supplementary else "") + tick + "/" + tag + "/"
            ledger = keep(home / "ledger.json", h, dest + "ledger.json")
            assert (ledger["clock"], ledger["tag"], ledger["draws"], ledger["seed"]) == (
                tick, tag, 10000, 78125391)
            if supplementary:
                assert ledger["primary"] == decision["seal"] and ledger["secondary"] == extended
            else:
                assert ledger["seal"] == decision["seal"]
            for k in ("scores", "comparisons"):
                keep(home / (k + ".csv"), ledger[k], dest + k + ".csv")

    base = source / "brief55a"
    decision = keep(base / "decision.json", receipt)
    assert set(decision["files"]) == {"counts", "coverage", "costs", "shared", "geometry"}
    for k, h in decision["files"].items():
        keep(base / (k + ".csv"), h)
    seal = proof("fore", "sealed.json", decision["seal"])
    split = proof("split", "manifest.json", decision["split"])
    lock = proof("orders", "locked.json", decision["lock"])
    assert split["eligible"] == decision["eligible"]
    assert seal["locked"] == decision["lock"] and seal["split"] == decision["split"]
    assert split["pilot"] == lock["pilot"]
    assert len(seal["files"]) == 3156 and len(lock["runs"]) == 8
    proof("orders", "costs.csv", lock["training"])
    proof("pilot", "pilot.json", lock["pilot"])
    proof("split", "mesh.json", split["mesh_hash"])
    for p, record in split["panels"].items():
        proof("split", p + "Sources.json", record["provenance"])
    sets("risk55a", decision["tests_used"])
    if audit:
        d = source / "span55a"
        m = keep(d / "summary.json", audit, "audit/summary.json")
        assert m["seal"] == decision["seal"] and (m["draws"], m["prng"]) == (10000, 78125391)
        for k in ("scores", "span"):
            keep(d / (k + ".csv"), m["files"][k], "audit/" + k + ".csv")
    if effects:
        d = source / "effects55a"
        m = keep(d / "audit.json", effects, "audit/audit.json")
        assert m["seal"] == decision["seal"] and (m["draws"], m["prng"]) == (10000, 78125391)
        keep(d / "values.csv", m["effects"], "audit/values.csv")
    if extended:
        second = proof("matrix", "supplement.json", extended)
        assert second["split"] == decision["split"] and second["lock"] == decision["lock"]
        assert len(second["files"]) == 384
        proof("matrix", "budget.csv", second["costs"])
        parcels = [digest(source / "extended55a" / str(i) / "ledger.json") for i in range(8)]
        sets("extended55a", parcels, supplementary=True)
    for name, original in copies.items():
        dest = out / name
        assert dest.resolve().is_relative_to(out.resolve())
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with dest.open("xb") as stream:
                stream.write(original.read_bytes())
        assert digest(dest) == digest(original), dest
    print("verified", len(copies), "files", receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("receipt")
    for option in ("audit", "effects", "extended"):
        cli.add_argument("--" + option)
    check(**vars(cli.parse_args()))
