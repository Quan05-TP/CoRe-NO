"""Run the bundled training coordinator with checksum-pinned incremental inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import threading
import zipfile


DATA = re.compile(
    r'data/(?:LDC|LDN|LR|LC|HX|HXN|RP|RD|RN|RW|LK|OP|OD|ON|AR0?|AA|AF|AG)/'
    r'(?:provenance\.json|[\w-]+\.npz|(?:train|val|test)/\w+\.npy)'
)
AIR = re.compile(r'air-cache/(?:cases-\d{4}\.zip|manifest\.json|source-tail\.dat|complete\.json)')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as reader:
        for block in iter(lambda: reader.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def merge_pins(pins, updates):
    check(isinstance(updates, dict), 'Expected a JSON object of input hashes')
    for name, digest in updates.items():
        check(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][\w.-]*\.zip', name),
              'Invalid input archive basename')
        check(isinstance(digest, str) and re.fullmatch('[a-fA-F0-9]{64}', digest),
              'Invalid input SHA-256')
        check(pins.setdefault(name, digest.lower()) == digest.lower(), 'Conflicting package pin')


def valid_member(name):
    return all(x not in ('', '.', '..') and '\\' not in x and ':' not in x
               for x in name.split('/'))


def directory(path):
    check(not path.is_symlink(), 'Unexpected directory link')
    path.mkdir(exist_ok=True)
    return path


def deploy(bundle, root):
    src = directory(root / 'src')
    directory(root / 'data')
    directory(root / 'air-cache')
    with zipfile.ZipFile(bundle) as app:
        pins = {}
        merge_pins(pins, json.loads(app.read('pins.json')))
        for name in app.namelist():
            if not name.startswith('src/'):
                continue
            check(valid_member(name), 'Unsafe application path')
            parent = root
            for part in name.split('/')[:-1]:
                parent = directory(parent / part)
            target = root / name
            content = app.read(name)
            check(not target.is_symlink(), 'Unexpected file link')
            if target.exists():
                check(target.read_bytes() == content, 'Source changed. Choose a fresh work directory.')
            else:
                with target.open('xb') as writer:
                    writer.write(content)
    sys.path.insert(0, str(src / 'zero423'))
    return pins


def extract(archive, digest, root):
    from run import inspect_data
    check(archive.is_file() and not archive.is_symlink(), 'Expected a regular package file')
    check(sha(archive) == digest, 'Input SHA-256 mismatch for ' + archive.name)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=root) as staging:
        members = [info for info in z.infolist() if not info.is_dir()]
        names = {m.filename for m in members}
        check(members and len(names) == len(members), 'Empty or duplicate archive members')
        check(sum(m.file_size for m in members) <= 32 << 30, 'Expanded package exceeds 32 GiB')
        for info in members:
            name = info.filename
            check(valid_member(name) and (DATA.fullmatch(name) or AIR.fullmatch(name))
                  and not stat.S_ISLNK(info.external_attr >> 16), 'Unsupported data member')
        z.extractall(staging, members=members)
        base = Path(staging) / 'data'
        if base.exists():
            for task in sorted(base.iterdir()):
                target = root / 'data' / task.name
                check(not target.is_symlink(), 'Unexpected task symlink')
                pin = inspect_data(base, task.name, False, False)
                if target.exists():
                    check(pin == inspect_data(target.parent, task.name, False, False),
                          'Conflicting input for ' + task.name)
                else:
                    task.rename(target)
                print('verified', task.name, flush=True)
        for item in sorted((Path(staging) / 'air-cache').glob('*')):
            target = root / 'air-cache' / item.name
            check(not target.is_symlink(), 'Unexpected cache link')
            if target.exists():
                check(sha(item) == sha(target), 'Airfoil cache conflict')
            else:
                item.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('zero423-run'))
    parser.add_argument('--inbox', type=Path, default=Path(sys.argv[0]).resolve().parent)
    parser.add_argument('--pins', type=Path, help='Optional additional JSON pin map, reread during training')
    parser.add_argument('--check', action='store_true', help='Verify available pinned inputs, without launching training')
    parser.add_argument('--idle-minutes', type=float, default=20)
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    root = directory(args.work).resolve()
    pins = deploy(Path(sys.argv[0]).resolve(), root)
    src = root / 'src'
    cache = root / 'air-cache'
    data = root / 'data'
    seen = set()

    def ingest():
        if args.pins:
            merge_pins(pins, json.loads(args.pins.read_text(encoding='utf-8-sig')))
        for name, digest in sorted(pins.items()):
            path = args.inbox / name
            if name not in seen and path.exists():
                extract(path, digest, root)
                seen.add(name)

    ingest()
    print('verified archives', len(seen), 'pending', len(pins) - len(seen), flush=True)
    if args.check:
        return 0

    import torch
    check(torch.cuda.device_count() == 4, 'Expose exactly four allocated CUDA devices')
    if (src / 'deps').exists():
        previous = os.environ.get('PYTHONPATH')
        os.environ['PYTHONPATH'] = str(src / 'deps') + (os.pathsep + previous if previous else '')
    subprocess.run([sys.executable, '-B', '-c',
                    'from xgboost import XGBRegressor; XGBRegressor()'], check=True)
    stop = threading.Event()

    def watch():
        materialized = False
        while not stop.is_set():
            try:
                ingest()
                if (not materialized and (cache / 'complete.json').is_file()
                        and len(list(cache.glob('cases-????.zip'))) == 200):
                    subprocess.run([sys.executable, '-B', str(src / 'zero423/air_stream.py'),
                                    'materialize', '--cache', str(cache), '--out', str(data)], check=True)
                    materialized = True
            except Exception as exc:
                print('input update failed', exc, flush=True)
            stop.wait(20)

    watcher = threading.Thread(target=watch)
    watcher.start()
    command = [sys.executable, '-B', '-u', str(src / 'zero423/rolling.py'), 'all',
               '--data', str(data), '--out', str(root / 'results'), '--devices', '0,1,2,3',
               '--generate-ch', '--idle-minutes', str(args.idle_minutes), '--poll-seconds', '4']
    try:
        with (root / 'train.log').open('a', encoding='utf-8') as log:
            with subprocess.Popen(command, cwd=src, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors='replace') as proc:
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                return proc.wait()
    finally:
        stop.set()
        watcher.join()


if __name__ == '__main__':
    sys.exit(main())
