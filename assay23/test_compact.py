from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from . import analysis_compact as C


class Digest(unittest.TestCase):
    def test_missing_and_angular_values(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"design.json").write_text(json.dumps(dict(seeds=[17, 23])))
            p = d / "signed.csv"
            p.write_text("arm,panel,seed,kind,depth,angle,auc,skill\n"
                         "A,Example,17,unit,3,3.14,,1\n"
                         "A,Example,23,unit,3,-3.14,.57,-.5\n")
            r, = C.digest(p, "signed", [17, 23])
            self.assertNotIn("angle", r)
            self.assertEqual(r["auc"], "")
            self.assertEqual(r["available_if_incomplete"], "auc=1")
            self.assertEqual(r["skill"], "0.25")
            self.assertEqual(r["depth"], "3")
            with self.assertRaises(ValueError):
                list(C.digest(p, "signed", [17, 23, 30]))
            with self.assertRaises(ValueError):
                list(C.digest(p, "signed", [17]))
            C.export(d, d/"mean", ["signed"])
            dest = d/"mean"/"signed.csv"
            info = json.loads((dest.parent/"diagnostic_hashes.json").read_bytes())
            self.assertEqual(info["signed"]["source"], C.checksum(p))
            self.assertEqual(info["signed"]["mean"], C.checksum(dest))

    def test_reject_duplicates(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"direction.csv"
            p.write_text("arm,panel,seed,gain\nHold,mix,9,0\n")
            v, = C.digest(p, "direction", [9, 13])
            self.assertEqual(v["seeds"], 1)
            p.write_text(p.read_text()+"Hold,mix,9,1\n")
            with self.assertRaises(ValueError):
                list(C.digest(p, "direction", [9, 13]))
