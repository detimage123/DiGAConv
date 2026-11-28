#!/usr/bin/env python3
"""Download the PanCollection author-maintained HF distribution, with resume/hash checks."""
import argparse
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.parse

import requests

REPO = 'elsting/PanCollection'
LOCK = threading.Lock()
ENDPOINT = 'https://huggingface.co'
DIRECT = False
VERIFY = False
SESSIONS = threading.local()
RESOLVED = {}
RESOLVE_LOCK = threading.Lock()
NEXT_RESOLVE = 0.0


def download_request(url, headers):
    global NEXT_RESOLVE
    if not hasattr(SESSIONS, 'session'):
        SESSIONS.session = requests.Session()
        SESSIONS.session.trust_env = not DIRECT
    base = url.split('?download=true')[0]
    # Resolve a CDN URL once per file, rather than contacting the mirror for
    # every byte range. Respect rate-limit backoff across all range workers.
    if base not in RESOLVED:
        with RESOLVE_LOCK:
            if base not in RESOLVED:
                delay = NEXT_RESOLVE-time.monotonic()
                if delay>0:time.sleep(delay)
                response=SESSIONS.session.get(url,headers=headers,stream=True,timeout=(30,90))
                if response.status_code==429:
                    NEXT_RESOLVE=time.monotonic()+max(60,int(response.headers.get('Retry-After','60')))
                    response.raise_for_status()
                response.raise_for_status()
                RESOLVED[base]=response.url
                return response
    response=SESSIONS.session.get(RESOLVED[base],headers=headers,stream=True,timeout=(30,90))
    if response.status_code in [401,403]:
        with RESOLVE_LOCK:RESOLVED.pop(base,None)
    return response


def log(message):
    with LOCK:
        print(time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), message, flush=True)


def download(entry, revision, root, attempts=8, range_workers=8):
    relative = entry['path']
    sensor = next(s for s in ('gf2', 'qb', 'wv3') if s in Path(relative).name)
    path = root / sensor / Path(relative).name
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.part')
    expected = entry['size']
    digest = entry.get('lfs', {}).get('oid')
    if path.exists() and path.stat().st_size == expected:
        log(f'EXISTS {path.name} {expected} bytes')
        return dict(path=str(path), size=expected, revision=revision, source=relative, sha256=digest, status='existing')
    if expected > 256*1024*1024 and range_workers > 1:
        return segmented(entry, revision, path, range_workers, attempts)
    for attempt in range(attempts):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            # Cache bust prevents expired signed CDN URLs from intermediary caches.
            url = f'{ENDPOINT}/datasets/{REPO}/resolve/{revision}/{urllib.parse.quote(relative)}?download=true&ts={time.time_ns()}'
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            with download_request(url, headers) as response:
                response.raise_for_status()
                if offset and response.status_code != 206:
                    offset = 0
                if response.status_code == 206:
                    actual_start = int(response.headers['Content-Range'].split()[1].split('-')[0])
                    if actual_start != offset:
                        raise RuntimeError(f'Range mismatch: requested {offset}, got {actual_start}')
                log(f'DOWNLOAD {path.name} from {offset}/{expected}')
                total, last = offset, time.monotonic()
                with partial.open('ab' if offset else 'wb') as handle:
                    for chunk in response.iter_content(4 * 1024 * 1024):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        total += len(chunk)
                        if time.monotonic() - last > 25:
                            log(f'PROGRESS {path.name} {total}/{expected} ({100*total/expected:.1f}%)')
                            last = time.monotonic()
            if partial.stat().st_size != expected:
                raise RuntimeError(f'Size mismatch {partial.stat().st_size} != {expected}')
            actual_digest = None
            if VERIFY:
                sha = hashlib.sha256()
                with partial.open('rb') as handle:
                    for chunk in iter(lambda: handle.read(16*1024*1024), b''):
                        sha.update(chunk)
                actual_digest = sha.hexdigest()
                if digest and actual_digest != digest:
                    partial.rename(partial.with_suffix('.bad-' + str(time.time_ns())))
                    raise RuntimeError('SHA256 mismatch; preserved invalid download separately')
            os.replace(partial, path)
            log(f'COMPLETE {path.name}')
            return dict(path=str(path), size=expected, revision=revision, source=relative, sha256=actual_digest, status='complete')
        except Exception as exc:
            log(f'RETRY {attempt+1}/{attempts} {path.name}: {exc}')
            if attempt + 1 == attempts:
                raise
            time.sleep(min(30, 2**attempt))


def segmented(entry, revision, path, workers, attempts):
    """Independent validated HTTP ranges avoid per-connection CDN throttling."""
    size, chunk_size = entry['size'], 32*1024*1024
    directory = path.with_suffix('.h5.chunks')
    directory.mkdir(exist_ok=True)
    contiguous = path.with_suffix(path.suffix+'.part')
    ranges = [(i, start, min(start+chunk_size, size)-1) for i,start in enumerate(range(0,size,chunk_size))]
    if contiguous.exists():
        with contiguous.open('rb') as source:
            for i,start,end in ranges:
                target = directory/f'{i:04d}'
                if end >= contiguous.stat().st_size:
                    break
                if not target.exists():
                    source.seek(start)
                    target.write_bytes(source.read(end-start+1))
    def fetch(spec):
        i, start, end = spec
        target = directory/f'{i:04d}'
        if target.exists() and target.stat().st_size == end-start+1:
            return end-start+1
        temp = target.with_suffix('.part')
        for attempt in range(attempts):
            try:
                offset = temp.stat().st_size if temp.exists() else 0
                url = f'{ENDPOINT}/datasets/{REPO}/resolve/{revision}/{urllib.parse.quote(entry["path"])}?download=true&ts={time.time_ns()}'
                with download_request(url, {'Range':f'bytes={start+offset}-{end}'}) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or not response.headers.get('Content-Range','').startswith(f'bytes {start+offset}-'):
                        raise RuntimeError('Server did not honor byte range')
                    with temp.open('ab' if offset else 'wb') as handle:
                        for block in response.iter_content(1024*1024):
                            if block:handle.write(block)
                if temp.stat().st_size != end-start+1:
                    raise RuntimeError('Incomplete byte range')
                os.replace(temp,target)
                return end-start+1
            except Exception as exc:
                if attempt+1 == attempts:raise
                log(f'RANGE RETRY {path.name} chunk {i}: {exc}')
                time.sleep(min(20,2**attempt))
    complete,last = 0,time.monotonic()
    log(f'SEGMENTED {path.name}: {len(ranges)} chunks, {workers} connections')
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(fetch, ranges):
            complete += result
            if time.monotonic()-last > 25 or complete == size:
                log(f'PROGRESS {path.name} {complete}/{size} ({100*complete/size:.1f}%)')
                last=time.monotonic()
    sha=hashlib.sha256()
    with contiguous.open('wb') as output:
        for i,_,_ in ranges:
            with (directory/f'{i:04d}').open('rb') as source:
                for block in iter(lambda:source.read(8*1024*1024),b''):
                    output.write(block)
                    if VERIFY:sha.update(block)
    digest=sha.hexdigest() if VERIFY else None
    expected_digest=entry.get('lfs',{}).get('oid')
    if VERIFY and expected_digest and digest != expected_digest:
        raise RuntimeError(f'SHA256 mismatch for {path.name}')
    os.replace(contiguous,path)
    for i,_,_ in ranges:(directory/f'{i:04d}').unlink()
    directory.rmdir()
    log(f'COMPLETE {path.name}')
    return dict(path=str(path),size=size,revision=revision,source=entry['path'],sha256=digest,status='complete')


def main():
    global ENDPOINT,DIRECT,VERIFY
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--sensors', nargs='+', choices=['gf2', 'qb', 'wv3'], default=['gf2', 'qb', 'wv3'])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--range-workers', type=int, default=8)
    parser.add_argument('--endpoint',default='https://huggingface.co')
    parser.add_argument('--direct',action='store_true')
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    ENDPOINT,DIRECT,VERIFY=args.endpoint.rstrip('/'),args.direct,args.verify
    args.root.mkdir(parents=True, exist_ok=True)
    response = requests.get(f'https://huggingface.co/api/datasets/{REPO}', timeout=40)
    response.raise_for_status()
    revision = response.json()['sha']
    response = requests.get(f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}?recursive=true', timeout=40)
    response.raise_for_status()
    entries = [e for e in response.json() if e.get('type') == 'file' and e['path'].endswith('.h5') and any(s in Path(e['path']).name for s in args.sensors)]
    order = {s: i for i, s in enumerate(args.sensors)}
    entries.sort(key=lambda e: (next(order[s] for s in args.sensors if s in e['path']), 0 if '/train_' in e['path'] else 1, e['path']))
    manifest = dict(repository=REPO, revision=revision, endpoint=ENDPOINT, verify_hash=VERIFY, entries=entries, downloads=[])
    manifest_path = args.root / 'download_manifest.json'
    def save():
        temp = manifest_path.with_suffix('.tmp')
        temp.write_text(json.dumps(manifest, indent=2) + '\n')
        os.replace(temp, manifest_path)
    save()
    log(f'REVISION {revision}; {len(entries)} files; {sum(e["size"] for e in entries)/1e9:.2f} GB')
    with futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        tasks = {executor.submit(download, e, revision, args.root, range_workers=args.range_workers): e for e in entries}
        for future in futures.as_completed(tasks):
            entry = tasks[future]
            try:
                manifest['downloads'].append(future.result())
            except Exception as exc:
                manifest['downloads'].append(dict(source=entry['path'], status='failed', error=str(exc)))
            save()
    failed = [e for e in manifest['downloads'] if e['status'] == 'failed']
    log(f'FINISHED {len(entries)-len(failed)}/{len(entries)} downloads')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
