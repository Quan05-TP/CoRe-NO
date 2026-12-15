import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .lanes import choose, pin
from .run import manifest, worker_ranks


class LaneTests(unittest.TestCase):
    def test_four_gpu_order(self):
        for lanes in (1, 3, 6):
            ranks = worker_ranks(lanes)
            self.assertEqual(ranks[:4], list(range(4)))
            self.assertEqual([ranks.count(i) for i in range(4)], [lanes]*4)
        for bad in (0, 9):
            with self.assertRaises(ValueError):
                worker_ranks(bad)

    def test_dag(self):
        rows = manifest()
        done, active, failed = set(), {}, set()
        for _ in range(4):
            row = choose(rows, done, active, failed, lambda t: t == 'AR')
            self.assertEqual(row['stage'], 'tune')
            self.assertNotIn(row['id'], active)
            active[row['id']] = True
        done.update(list(active)[:3])
        active = {k: v for k, v in active.items() if k not in done}
        self.assertEqual(choose(rows, done, active, failed, lambda t: t == 'AR'), rows[3])
        failed.add(rows[3]['id'])
        self.assertEqual(choose(rows, done, active, failed, lambda t: t == 'AR'), rows[4])
        self.assertIsNone(choose(rows, done, active, failed, lambda t: False))

    def test_no_duplicate_or_missing_jobs(self):
        rows = [r for r in manifest() if r['task'] in ('HX','LDC','Lake')]
        done, active = set(), set()
        while len(done) < len(rows):
            while len(active) < 4:
                r = choose(rows, done, active, set(), lambda t: True)
                if r is None:
                    break
                self.assertNotIn(r['id'], active | done)
                self.assertTrue(set(filter(None,r['depends_on'].split('|'))) <= done)
                active.add(r['id'])
            self.assertTrue(active)
            done.add(active.pop())
        self.assertEqual(len(done), len(rows))

    def test_concurrency_pin(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'lanes.json'
            def save(data, path):
                path.write_text(json.dumps(data))
            pin(p, dict(lanes=3), save)
            pin(p, dict(lanes=3), save)
            with self.assertRaises(ValueError):
                pin(p, dict(lanes=4), save)
            self.assertEqual(json.loads(p.read_text()), dict(lanes=3))
