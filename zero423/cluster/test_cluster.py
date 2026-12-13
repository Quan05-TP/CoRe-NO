"""Standard-library regression checks for the offline application builder."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from build_app import TRAINING
from entry import merge_pins, valid_member


class ClusterAppTest(unittest.TestCase):
    def test_paths_and_pins(self):
        self.assertFalse(valid_member('src/../../file'))
        self.assertFalse(valid_member('/absolute'))
        self.assertFalse(valid_member('src/x\\y'))
        self.assertTrue(valid_member('src/zero423/run.py'))
        pins = {}
        merge_pins(pins, {'first.zip': 'A' * 64})
        self.assertEqual(pins['first.zip'], 'a' * 64)
        with self.assertRaises(ValueError):
            merge_pins(pins, {'first.zip': 'b' * 64})
        with self.assertRaises(ValueError):
            merge_pins(pins, {'../second.zip': 'b' * 64})

    def test_build(self):
        script = Path(__file__).resolve().with_name('build_app.py')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'zero423'
            for name in TRAINING:
                f = source / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b'# test placeholder\n')
            item = root / 'example.zip'
            item.write_bytes(b'test content excluded from application')
            digest = hashlib.sha256(item.read_bytes()).hexdigest()
            pinfile = root / 'pins.json'
            pinfile.write_text(json.dumps({item.name: digest}), encoding='utf-8')
            outputs = []
            for flags in (['--package', str(item)], ['--pin', item.name + '=' + digest],
                          ['--pins', str(pinfile)]):
                dest = root / ('app%d.zip' % len(outputs))
                subprocess.run([sys.executable, '-B', str(script), '--source', str(source),
                                '--output', str(dest), *flags], check=True, capture_output=True)
                outputs.append(dest.read_bytes())
                with zipfile.ZipFile(dest) as z:
                    self.assertNotIn(item.name, z.namelist())
                    self.assertEqual(json.loads(z.read('pins.json')), {item.name: digest})
            self.assertEqual(len(set(outputs)), 1)


if __name__ == '__main__':
    unittest.main()
