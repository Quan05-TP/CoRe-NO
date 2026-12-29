"""Hash-check small result artifacts without importing the training stack."""
from pathlib import Path
import argparse
from .publish_sealed import digest, read


def check(source, out, receipt, *, audit=None, effects=None, influence=None, wave=None, decode=None, replay=None):
    copies = {}

    def keep(f, expected, name=None):
        assert f.is_file() and not f.is_symlink() and digest(f) == expected, f
        key = name or f.name
        assert key not in copies
        copies[key] = f
        if f.suffix == ".json":
            return read(f, expected)

    def proof(folder, name, expected):
        return keep(source / (folder + "59a") / name, expected, "proof/" + name)

    def sets(folder, certificate):
        assert len(certificate) == 8
        for i, h in enumerate(certificate):
            tick = ("time", "fixed")[i // 4]
            tag = ("gap14", "all", "gap4", "gap8")[i % 4]
            home = source / folder / str(i)
            dest = tick + "/" + tag + "/"
            ledger = keep(home / "ledger.json", h, dest + "ledger.json")
            assert (ledger["clock"], ledger["tag"], ledger["draws"], ledger["seed"]) == (
                tick, tag, 10000, 9104298)
            assert ledger["seal"] == decision["seal"]
            for k in ("scores", "comparisons"):
                keep(home / (k + ".csv"), ledger[k], dest + k + ".csv")

    base = source / "brief59a"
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
    assert len(seal["files"]) == 6818 and len(lock["runs"]) == 8
    proof("orders", "costs.csv", lock["training"])
    proof("pilot", "pilot.json", lock["pilot"])
    proof("split", "mesh.json", split["mesh_hash"])
    for p, record in split["panels"].items():
        proof("split", p + "Sources.json", record["provenance"])
    sets("risk59a", decision["tests_used"])
    if audit:
        d = source / "span59a"
        m = keep(d / "summary.json", audit, "audit/summary.json")
        assert m["seal"] == decision["seal"] and (m["draws"], m["prng"]) == (10000, 9104298)
        for k in ("scores", "span"):
            keep(d / (k + ".csv"), m["files"][k], "audit/" + k + ".csv")
    if effects:
        d = source / "effects59a"
        m = keep(d / "audit.json", effects, "audit/audit.json")
        assert m["seal"] == decision["seal"] and (m["draws"], m["prng"]) == (10000, 9104298)
        keep(d / "values.csv", m["effects"], "audit/values.csv")
    if influence:
        d = source / "influence59a"
        m = keep(d / "proof.json", influence, "influence/proof.json")
        assert m["decision"] == receipt
        for k in ("sensitivity", "pipeline"):
            keep(d / (k + ".csv"), m[k], "influence/" + k + ".csv")
    if wave:
        d = source / "pulse59a"
        m = keep(d / "proof.json", wave, "waves/proof.json")
        assert m["decision"] == receipt
        for k in ("templates", "seeds", "results"):
            keep(d / (k + ".csv"), m["files"][k], "waves/" + k + ".csv")
    if decode:
        assert wave
        d = source / "known59a"
        m = keep(d / "proof.json", decode, "waves/decoder.json")
        assert m["parent"] == wave
        for k in ("summary", "costs"):
            keep(d / (k + ".csv"), m["files"][k], "waves/" + k + ".csv")
    if replay:
        keep(base / "replay2.log", replay, "audit/point_check.txt")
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
    for option in ("audit", "effects", "influence", "wave", "decode", "replay"):
        cli.add_argument("--" + option)
    check(**vars(cli.parse_args()))
