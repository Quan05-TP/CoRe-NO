"""Resume the pinned training executable, using the original workspace data and output paths."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
pinned = root/"cache"/"v3"/"main_source"
sys.path.insert(0,str(pinned))
import run_local_icml_benchmarks as runner

hashes = runner.source_digests()
report = json.loads((root/"results"/"local_3benchmarks_v3_report.json").read_text())
assert report["source_sha256"] == hashes
# Verify executable provenance before redirecting only the data/output root.
runner.ROOT = root
runner.source_digests = lambda: hashes
sys.argv = [str(pinned/"run_local_icml_benchmarks.py"),"--resume"]
runner.main()
