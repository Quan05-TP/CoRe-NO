"""Check the released aggregate records or the identical original cluster outputs.

From the repository root use python -m infer60.verify478.
For the cluster, append --cluster /path/to/output-root. No training or data download.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

PINS = {
    "vfit447a": "7b9dd0abc7dc11ffecc6f3253183e8f8ad512be8b6e08ea259eac54c9030d8eb",
    "measure448a": "8dc79cc0cb663f29a0b8a5c25a62658be7ace075de76cfb4a787e03b20e8309d",
    "purge456a": "751a2dd815e0daf0e4d6440114cf7077aaa25dfe3fa175c317a0b9957e50f6e5",
    "score457a": "36fe841a3143270ed63086d4e1c12e3baf740e40d4d25d85532da8c47a428029",
    "layout458a": "3ee328d858daa36df1eea1f308188fb737b4fd3299dd54889660b6e68a6fd2f5",
    "choose459a": "6b3b05a9189edbd4956d2716baec455d533d1a9de2dbab779d7d3587bfe69eed",
    "select460a": "ca664272829add6f23232ab1027a46b7fa0be2c5ee24b3bc57c721c737c38176",
    "action461a": "b660eb3fec3811b4852f30112474ffd45f6eec29453b06858a595611f88368b9",
    "outcome462a": "e2919931e3ed7c60de87a70e79be443660c84e80ce92f4cfc89e49fd977d8fd6",
    "check464a": "8668258d433b7b9c7ed1307f88bbd482a918668516555decef5d2b4a3060a416",
    "profiles466a": "f5f8255f58ba9455e464f0fe139685b4c0f2b5b6c7c2f7c74e088ee62325a7a7",
    "screen468a": "22c33156a72676bd4c5a428e6e9109598c3ffe89257617ca7344238ffd50debf",
    "steer469a": "33b18af825bfd6aedbc7227816aef14c9f23035607e0e09abc0a31ef9f75dc26",
    "phase470a": "0979dcba30b00f7a5c4dc10715efba25516d981eb47b019ada9da55fa4ac01f3",
    "hybrid471a": "b547e8038eec6e6608bb29b79d7263f22da1e655f896a483f287191e43658977",
    "shot472a": "9b9ed0e16a0a5577e564604ab410dd7b1862760604ffacb1fdcb9770e48dccc6",
    "depth473a": "673425a46cae61d27f21c2d4690d6f21d59e02b9802acccf06efa3a04da8f1c6",
    "ledger474a": "eb3d8b4be5c9064b0910608f341da9284785bcb9507a1e131a451a30e55a841e",
    "factor475a": "b45e5ca78b65ebb7f3e6836edd76288766ce92b2a788d298a433782721f41a05",
    "paired476b": "61828efe7d4e13a1d10555e77d3cdacaac4c56bd416ff934efa4383ffc9fe54a",
    "directions477a": "2f35db5bf4880bf619d0ea762144a04672f12076d9349894c9729df02c47a733"
}
LOCKS = ("vfit447a", "purge456a", "select460a", "action461a", "shot472a", "factor475a")


def check(ok, about):
    if not ok:
        raise ValueError(str(about))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(cluster=None):
    total = 0
    for name, digest in PINS.items():
        number = re.search(r"[0-9]+", name)[0]
        root = cluster / name if cluster is not None else Path(__file__).parent / ("probes" + number)
        check(sha(root / "sealed.json") == digest, name)
        entries = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["sha256"]
        check(entries.get("sealed.json") == digest, name)
        for filename, expected in entries.items():
            check(re.fullmatch(r"[a-zA-Z0-9_]+[.](?:csv|json|md)", filename), filename)
            check(sha(root / filename) == expected, (name, filename))
            total += 1
        if cluster is not None and name in LOCKS:
            check((root / "published.sha").read_text(encoding="ascii").strip() == digest, name)
    check(total == 57 and len(PINS) == 21, total)
    print("Verified", len(PINS), "groups and", total, "manifest entries")
    if cluster is not None:
        print("Verified", len(LOCKS), "publication marks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cluster", type=Path)
    verify(cli.parse_args().cluster)
