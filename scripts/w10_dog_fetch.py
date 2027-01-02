#!/usr/bin/env python
"""W10 Day 1: fetch and verify the Boros, Magyari et al. 2024 dog EEG deposit (Figshare article 24499297, public, no login).

  python scripts/w10_dog_fetch.py                 # download what is missing (1.0 GB), verify, check the manifest
  python scripts/w10_dog_fetch.py --verify-only   # no network: check data/dog_boros2024/ against the manifest

Each download is checked against the size and md5 that Figshare publishes. The sha-256 of every file is in
data/manifests/dog_boros2024.sha256 (format of `sha256sum -c`), which is committed. A file that differs from the
committed manifest is an error; --write-manifest replaces the manifest. The three .avi videos are skipped.
"""
import argparse
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('FLYBRAIN_DOG_DIR') or ROOT / 'data' / 'dog_boros2024').expanduser()
MANIFEST = ROOT / 'data' / 'manifests' / 'dog_boros2024.sha256'
API = 'https://api.figshare.com/v2/articles/24499297'
SKIP = ('.avi',)
CHUNK = 1 << 20


def listing():
    with urllib.request.urlopen(API, timeout=60) as r:
        return json.load(r)['files']


def wanted(files):
    """Files to fetch. A name that is not a plain file name is refused: it decides where we write."""
    out = [f for f in files if not f['name'].lower().endswith(SKIP)]
    for f in out:
        if Path(f['name']).name != f['name'] or f['name'] in ('', '.', '..'):
            raise SystemExit(f'unsafe file name in the listing: {f["name"]!r}')
    return out


def digest(path, kind):
    h = hashlib.new(kind)
    with open(path, 'rb') as f:
        while buf := f.read(CHUNK):
            h.update(buf)
    return h.hexdigest()


def check(path, meta):
    if path.stat().st_size != meta['size']:
        raise SystemExit(f'{path.name}: {path.stat().st_size} bytes, Figshare lists {meta["size"]}')
    if digest(path, 'md5') != meta['computed_md5']:
        raise SystemExit(f'{path.name}: md5 does not match Figshare')


def fetch(meta, tries=4):
    out, part = DATA / meta['name'], DATA / (meta['name'] + '.part')
    if not out.exists():
        for k in range(tries):
            try:
                with urllib.request.urlopen(meta['download_url'], timeout=120) as r, open(part, 'wb') as f:
                    while buf := r.read(CHUNK):
                        f.write(buf)
                if part.stat().st_size == meta['size']:
                    break
            except OSError:
                if k == tries - 1:
                    raise
        check(part, meta)
        part.rename(out)
    check(out, meta)
    return out


def read_manifest(path):
    return {name: sha for sha, name in (line.split('  ', 1) for line in path.read_text().splitlines() if line)}


def write_manifest(path, sums):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'{sums[n]}  {n}\n' for n in sorted(sums)))


def compare(sums, known):
    """Problems between the files on disk and the manifest, as text; empty when they agree."""
    return ([f'missing: {n}' for n in sorted(known.keys() - sums.keys())]
            + [f'not in the manifest: {n}' for n in sorted(sums.keys() - known.keys())]
            + [f'changed: {n}' for n in sorted(known.keys() & sums.keys()) if known[n] != sums[n]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--verify-only', action='store_true')
    ap.add_argument('--write-manifest', action='store_true')
    a = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if not a.verify_only:
        files = wanted(listing())
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(fetch, files))
        print(f'{len(files)} files, {sum(f["size"] for f in files) / 1e9:.3f} GB, size and md5 as Figshare lists them')
    paths = [p for p in DATA.iterdir() if p.is_file() and p.suffix not in (*SKIP, '.part')]
    with ThreadPoolExecutor(4) as ex:
        sums = dict(zip([p.name for p in paths], ex.map(lambda p: digest(p, 'sha256'), paths)))
    if a.write_manifest or (not MANIFEST.exists() and not a.verify_only):
        write_manifest(MANIFEST, sums)
        print('wrote', MANIFEST)
    if not MANIFEST.exists():
        raise SystemExit(f'no manifest at {MANIFEST}')
    if bad := compare(sums, read_manifest(MANIFEST)):
        raise SystemExit('\n'.join(bad))
    print(f'{len(sums)} files match the manifest')


if __name__ == '__main__':
    main()
