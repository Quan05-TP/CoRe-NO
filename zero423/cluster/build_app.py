"""Build a portable, offline Python zip application for the rolling 423-run job."""
import argparse
import json
from pathlib import Path
import zipfile

from entry import check, merge_pins, sha, valid_member


# Public PyPI release xgboost-cpu 2.1.4, manylinux2014 x86_64.
WHEEL_SHA256 = 'ac3281127b2f77f6c62e8699216b0974a1c4a442ee6162eb94256c01df7cd1f5'
TRAINING = (
    'air_stream.py', 'baselines.py', 'conditional_layer.py', 'engine.py', 'episodes.py',
    'fetch_air.py', 'lake_metric.py', 'network.py', 'other_data.py', 'report.py', 'rolling.py',
    'run.py', 'schedule.py', 'tree_job.py', 'cht/__init__.py', 'cht/generate.py',
    'cht/physics.py', 'cht/score.py',
)


def payload(args):
    pins = {}
    if args.pins:
        merge_pins(pins, json.loads(args.pins.read_text(encoding='utf-8-sig')))
    for item in args.pin:
        name, sep, digest = item.partition('=')
        check(sep, 'Expected --pin NAME.zip=SHA256')
        merge_pins(pins, {name: digest})
    for path in args.package:
        merge_pins(pins, {path.name: sha(path)})
    assets = {'__main__.py': Path(__file__).with_name('entry.py').read_bytes(),
              'pins.json': json.dumps(pins, sort_keys=True, indent=2).encode('ascii')}
    for name in TRAINING:
        path = args.source / name
        check(not path.is_symlink() and path.resolve().is_relative_to(args.source.resolve()),
              'Unsafe source file')
        assets['src/zero423/' + name] = path.read_bytes()
    if args.wheel:
        check(sha(args.wheel) == WHEEL_SHA256, 'Unexpected CPU wheel SHA-256')
        with zipfile.ZipFile(args.wheel) as wheel:
            for info in wheel.infolist():
                if info.is_dir():
                    continue
                name = 'src/deps/' + info.filename
                check(valid_member(name) and name not in assets, 'Unexpected wheel member')
                assets[name] = wheel.read(info)
    return assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent.parent,
                        help='Path to the zero423 source tree')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pin', action='append', default=[], help='NAME.zip=SHA256, repeatable')
    parser.add_argument('--pins', type=Path, help='Initial JSON mapping of package basename to SHA-256')
    parser.add_argument('--package', action='append', type=Path, default=[],
                        help='Compute a pin from a trusted local package. No data are embedded.')
    parser.add_argument('--wheel', type=Path, help='Optional pinned CPU-only Linux x86_64 wheel')
    args = parser.parse_args()
    files = payload(args)
    # Stable order and timestamps, no host paths, platform-dependent file modes or private inputs.
    with zipfile.ZipFile(args.output, 'x') as app:
        for name, content in sorted(files.items()):
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            app.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=3)
    with zipfile.ZipFile(args.output) as app:
        check(app.testzip() is None, 'Application CRC verification failed')
    print(sha(args.output), args.output.name)


if __name__ == '__main__':
    main()
