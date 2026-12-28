#!/usr/bin/env python
"""W9 Day 1: fetch and verify the Willett speech-BCI deposit (Dryad doi:10.5061/dryad.x69p8czpq, CC0).

Dryad serves files only to signed-in users, so this needs DRYAD_TOKEN (environment or the gitignored .env).
A token lasts 10 hours. A new Dryad
account cannot download at all at first: Dryad answers 429 with the reason, in the browser too.
Files downloaded by hand in a browser into data/willett/ are verified and extracted the same way.

  python scripts/w9_willett_fetch.py                    # sentences, diagnosticBlocks, tuningTasks, competitionData
  python scripts/w9_willett_fetch.py --only sentences   # one archive and the readmes
  python scripts/w9_willett_fetch.py --verify-only      # no network download: check what is there, extract, md5

Every file is checked against the sha-256 that Dryad publishes before it is used. MD5SUMS.txt is written next to
the data. The language models and derived.tar.gz (RNN tfRecords) are not fetched: Week 9 does not use them.
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('FLYBRAIN_WILLETT_DIR') or ROOT / 'data' / 'willett').expanduser()   # as in the loader
API = 'https://datadryad.org'
DOI = 'doi:10.5061/dryad.x69p8czpq'
ARCHIVES = ('sentences', 'diagnosticBlocks', 'tuningTasks', 'competitionData')   # in download order
CHUNK = 1 << 22


def token():
    if os.environ.get('DRYAD_TOKEN'):
        return os.environ['DRYAD_TOKEN'].strip()
    env = ROOT / '.env'
    if env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith('DRYAD_TOKEN='):
                return line.split('=', 1)[1].strip().strip('"\'') or None
    return None


def get_json(path):
    with urllib.request.urlopen(API + path, timeout=60) as r:
        return json.load(r)


def listing():
    """{name: dict(size, sha256, href)} of the latest published version."""
    ds = get_json('/api/v2/datasets/' + urllib.parse.quote(DOI, safe=''))
    files = get_json(ds['_links']['stash:version']['href'] + '/files?per_page=100')['_embedded']['stash:files']
    return {f['path']: dict(size=f['size'], sha256=f['digest'], href=f['_links']['stash:download']['href'])
            for f in files}


def wanted(files, only):
    archives = [f'{a}.tar.gz' for a in (only or ARCHIVES)]
    return [n for n in files if n.endswith('.txt') or n == 'README.md'] + archives


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def signed_url(href, tok):
    """Dryad answers with a redirect to storage. The token goes to Dryad only, never to the redirect target."""
    req = urllib.request.Request(API + href, headers={'Authorization': f'Bearer {tok}'})
    try:
        urllib.request.build_opener(_NoRedirect).open(req, timeout=60).close()
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            return urllib.parse.urljoin(API, e.headers['Location'])
        raise SystemExit(f'Dryad refused {href}: HTTP {e.code} {e.read(500).decode(errors="replace")}')
    raise SystemExit(f'Dryad did not redirect {href} to a file')


def download(name, meta, tok):
    out, part = DATA / name, DATA / (name + '.part')
    if out.exists():
        return
    have = part.stat().st_size if part.exists() else 0
    if have < meta['size']:
        req = urllib.request.Request(signed_url(meta['href'], tok), headers={'Range': f'bytes={have}-'} if have else {})
        with urllib.request.urlopen(req, timeout=120) as r, open(part, 'ab' if r.status == 206 else 'wb') as f:
            while buf := r.read(CHUNK):
                f.write(buf)
    part.rename(out)


def digests(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, 'rb') as f:
        while buf := f.read(CHUNK):
            md5.update(buf)
            sha.update(buf)
    return md5.hexdigest(), sha.hexdigest()


def check(name, meta):
    """md5 of a file whose size and sha-256 match Dryad; otherwise stop."""
    p = DATA / name
    if p.stat().st_size != meta['size']:
        raise SystemExit(f'{name}: {p.stat().st_size} bytes, Dryad lists {meta["size"]} (incomplete download?)')
    md5, sha = digests(p)
    if sha != meta['sha256']:
        raise SystemExit(f'{name}: sha-256 does not match Dryad')
    return md5


def extract(name):
    """Unpack into its own directory. The 'data' filter rejects paths and links that leave it."""
    out = DATA / 'extracted' / name.removesuffix('.tar.gz')
    done = out / '.complete'
    if done.exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(DATA / name) as t:
        t.extractall(out, filter='data')
    done.touch()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', nargs='+', choices=ARCHIVES)
    ap.add_argument('--verify-only', action='store_true')
    ap.add_argument('--jobs', type=int, default=3, help='files handled at the same time')
    a = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    files = listing()
    names = wanted(files, a.only)
    if not a.verify_only:
        tok = token()
        missing = [n for n in names if not (DATA / n).exists()]
        if missing and not tok:
            sys.exit('DRYAD_TOKEN is not set and these files are missing: ' + ', '.join(missing))
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda n: download(n, files[n], tok), missing))
    here = [n for n in names if (DATA / n).exists()]
    with ThreadPoolExecutor(a.jobs) as ex:
        md5 = dict(zip(here, ex.map(lambda n: check(n, files[n]), here)))
        list(ex.map(extract, [n for n in here if n.endswith('.tar.gz')]))
    sums = DATA / 'MD5SUMS.txt'
    old = dict(reversed(line.split('  ', 1)) for line in sums.read_text().splitlines()) if sums.exists() else {}
    sums.write_text(''.join(f'{h}  {n}\n' for n, h in sorted({**old, **md5}.items())))
    print(f'verified {len(here)} of {len(names)} files in {DATA}')
    absent = [n for n in names if n not in here]
    if absent:
        print('not present: ' + ', '.join(absent))


if __name__ == '__main__':
    main()
