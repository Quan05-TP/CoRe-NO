"""Hash-check small result artifacts without importing the training stack."""
from pathlib import Path
import argparse
from .publish_sealed import digest, read


def check(source, out, receipt, parent):
    copies = {}

    def keep(f, expected, name=None):
        assert f.is_file() and not f.is_symlink() and digest(f) == expected, f
        key = name or f.name
        assert key not in copies
        copies[key] = f
        if f.suffix == ".json":
            return read(f, expected)

    def proof(folder, name, expected):
        return keep(source / (folder + "58a") / name, expected, "proof/" + name)

    def sets(folder, certificate):
        assert len(certificate) == 8
        for i, h in enumerate(certificate):
            tick = ("time", "fixed")[i // 4]
            tag = ("gap14", "all", "gap4", "gap8")[i % 4]
            home = source / folder / str(i)
            dest = tick + "/" + tag + "/"
            ledger = keep(home / "ledger.json", h, dest + "ledger.json")
            assert (ledger["clock"], ledger["tag"], ledger["draws"], ledger["seed"]) == (
                tick, tag, 10000, 29131271)
            assert ledger["seal"] == decision["seal"]
            for k in ("scores", "comparisons"):
                keep(home / (k + ".csv"), ledger[k], dest + k + ".csv")

    base = source / "brief58a"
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
    assert len(seal["files"]) == 3384 and len(lock["runs"]) == 8
    proof("orders", "costs.csv", lock["training"])
    proof("pilot", "pilot.json", lock["pilot"])
    old = read(parent/"locked.json", digest(parent/"locked.json"))
    assert lock["training"] == old["training"] == digest(parent/"costs.csv")
    assert lock["readers"] == old["readers"] and lock["policies"] == old["policies"]
    for x, y in zip(old["runs"], lock["runs"]):
        assert x["reader"] == y["reader"] and x["slot"] == y["slot"]
        for tick in ("time", "fixed"):
            assert x["stage"][tick]["policies"] == y["stage"][tick]["policies"]
    for p, record in split["panels"].items():
        proof("split", p + "Sources.json", record["provenance"])
    sets("risk58a", decision["tests_used"])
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
    cli.add_argument("parent", type=Path)
    check(**vars(cli.parse_args()))
