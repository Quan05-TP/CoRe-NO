"""Check the descriptive rank audit without access to training data."""
import csv
from pathlib import Path
from unittest import TestCase

import numpy as np
from . import analysis as S, ranks, review


class RankTest(TestCase):
    def test_single_baseline_tables(self):
        roster = {S.IDS[j][1] for j in S.POOLS["h50"]}
        self.assertEqual(set(review.REFERENCES), roster)
        rows = review.named_comparisons()
        self.assertEqual(len({(r["method"], r["panel"]) for r in rows}), 651)
        self.assertEqual(len(review.read()), 630)
        for name in roster:
            cases = [r for r in rows if r["method"] == name]
            self.assertEqual(len(cases), 21)
            self.assertEqual(sum(r["replicated"] for r in cases), 13)
            self.assertTrue(all(r["replicated"] or not r["passed"] for r in cases))

    def test_reselection_and_ties(self):
        # In the point estimate the first two controls tie. In alternate
        # seed rows a different pair wins. A fixed runner-up would fail.
        z = np.ones((9, len(S.IDS)))
        z[0, :4] = (1, 1, 2, 1)
        z[1::2, :4] = (1, 3, 2, 1.5)
        z[2::2, :4] = (3, 1, 2, 1.5)
        a = ranks.compare(S, z, 3, [0, 1, 2])
        self.assertEqual((a["rank"], a["beaten"], a["tied"]), (1, 1, 2))
        self.assertEqual((a["bestWins"], a["secondWins"]), (0, 8))
        self.assertEqual(a["secondGain"], 0)
        self.assertTrue(np.isnan(a["secondLo"]))
        self.assertEqual(a["secondPassClock"], 0)
        with self.assertRaises(AssertionError):
            ranks.compare(S, z, 3, [1, 1, 2])
        with self.assertRaises(AssertionError):
            ranks.compare(S, z, 3, [0, 1, 3])

    def test_resampled_runner_up(self):
        z = np.ones((S.FIRST + S.DRAWS, len(S.IDS)))
        z[::2, :4] = (1, 3, 2, 1.5)
        z[1::2, :4] = (3, 1, 2, 1.5)
        a = ranks.compare(S, z, 3, [0, 1, 2])
        self.assertEqual(a["rank"], 2)
        self.assertEqual(a["bestGain"], -50.)
        self.assertEqual(a["secondGain"], 25.)
        self.assertEqual(a["secondLo"], 25.)
        self.assertEqual(a["secondHi"], 25.)
        self.assertEqual(a["secondPassClock"], 1)

    def test_against_released_tables(self):
        root = Path(__file__).resolve().parent.parent
        def read(path):
            with path.open(encoding="utf8") as f:
                return list(csv.DictReader(f))
        for stage, folder in ranks.STUDIES.items():
            base = root / folder / "report"
            rows = read(base / "ranking.csv")
            seen = set()
            for archive in {r["archive"] for r in rows}:
                by_method = {}
                for a in read(base / archive / "pairs.csv"):
                    if a["layout"] == "Cross":
                        by_method[a["panel"], a["delay"], a["clock"], a["method"]] = float(a["ref"])
                leaders = {(a["panel"], a["delay"], a["clock"], a["pool"]): a
                           for a in read(base / archive / "leaders.csv") if a["rule"] == "common"}
                for r in (r for r in rows if r["archive"] == archive):
                    key = r["panel"], r["delay"], r["clock"]
                    pool = r["pool"]
                    self.assertNotIn((*key, pool), seen)
                    seen.add((*key, pool))
                    self.assertEqual(int(r["beaten"]) + int(r["rank"]) + int(r["tied"]),
                                     int(r["rivals"]) + 1)
                    for which in ("best", "second"):
                        ref = by_method[key + (r[which],)]
                        self.assertAlmostEqual(ref, float(r[which + "Ref"]), places=8)
                        self.assertAlmostEqual(100 * (1 - float(r["risk"]) / ref),
                                               float(r[which + "Gain"]), places=6)
                    if pool in ("refitLift", "originalPlusSize"):
                        continue
                    a = leaders[key + (pool,)]
                    self.assertEqual(a["winner"], "Cross." + r["best"])
                    for m in ("gain", "wins", "passClock", "lo", "hi"):
                        self.assertEqual(a[m], r["best" + m[0].upper() + m[1:]])
            self.assertEqual(len(seen), {50: 204, 51: 306, 52: 120}[stage])
