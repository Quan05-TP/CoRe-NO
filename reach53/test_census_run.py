"""Structural and integrity checks for the staged runner."""
import unittest
import tempfile
from pathlib import Path
from . import run_census as run


class StagedTest(unittest.TestCase):
    def test_boundaries(self):
        pins = ("A", "B", "C", "D")
        known = {}
        for phase in run.PHASES:
            work = []
            for rank in (0, 1):
                for g in range(4):
                    parts = list(run.chain(phase, rank*4+g, str(g), pins))
                    self.assertTrue(parts and all(p.gpu == str(g) for p in parts))
                    work.extend(parts)
                for jobs in run.auxiliary(phase, rank, pins, Path("history")):
                    work.extend(jobs)
            work.extend(run.finish(phase, pins, Path("history")))
            for job in work:
                self.assertNotIn(job.log, known)
                known[job.log] = phase
                self.assertTrue((run.ROOT / "reach53" / (job.module + ".py")).is_file())
                if phase in ("orders", "predict", "controls"):
                    self.assertFalse(any("answer" in str(q) for q in job.args))
        self.assertEqual(sum("fore55a/linear" in p.as_posix() for p in known), 6)
        self.assertEqual(sum("reader55a/lane" in p.as_posix() for p in known), 8)
        self.assertEqual(sum("field55a/retrieve" in p.as_posix() for p in known), 2)

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            for pin in run.PINS:
                p = home / pin
                p.parent.mkdir()
                p.write_text('{"eligible":true}')
            hashes = [run.digest(home / pin) for pin in run.PINS]
            run.verify(home, "score", hashes)
            with self.assertRaises(ValueError):
                run.verify(home, "score", hashes[:2] + ["bad"])
            with self.assertRaises(ValueError):
                run.verify(home, "predict", ["bad", hashes[1]])
            with self.assertRaises(FileNotFoundError):
                run.verify(home, "extended", hashes)
            (home / run.PINS[0]).write_text('{"eligible":false}')
            with self.assertRaises(ValueError):
                run.verify(home, "orders", [run.digest(home / run.PINS[0])])
