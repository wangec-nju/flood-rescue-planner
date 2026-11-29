#!/usr/bin/env python3
"""Fetch the explicitly pinned Hengzhou release into a separate evidence directory."""
import argparse
import concurrent.futures
import fcntl
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/hengzhou-upstream/release-hengzhou-v1'
FILES = OUT / 'files'
API = 'https://api.github.com/repos/wangec-nju/flood-rescue-planner/releases/tags/hengzhou-v1'
PINS = {
    's2_pre_mosaic.tif': (866458616, '1cbc64c170e3b5da3ae00962363d1b8ec95ce01fe15c1988ffa9f702f464023e'),
    'static_dem.tif': (157130482, '3efe194f7cfc02dcc93bc6545e4a3d2b22776ace3be56b79c6ff8808027bdd9d'),
    'static_hand.tif': (191760493, '2996b1e66347563ecd87e80479eec861bf47616faab405ae365e21f51eabc5c7'),
    'static_slope.tif': (195155250, 'ef1d1f28e7b41f05966cc32f91fa630717288139a6971c6995c4c8c16a54f88a'),
}

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def raster_check(path):
    import numpy as np
    import rasterio
    bands = []
    with rasterio.open(path) as ds:
        expected_count = 6 if path.name == 's2_pre_mosaic.tif' else 1
        grid_ok = ds.shape == (7399, 8676) and ds.crs.to_epsg() == 32649 and tuple(ds.transform)[:6] == (10.0, 0.0, 272290.0, 0.0, -10.0, 2560770.0)
        for b in range(1, ds.count + 1):
            valid = masked = nonfinite = 0
            low, high = None, None
            for _, win in ds.block_windows(b):
                arr = ds.read(b, window=win, masked=True)
                vals = arr.compressed()
                masked += arr.size - vals.size
                finite = np.isfinite(vals)
                nonfinite += int((~finite).sum())
                vals = vals[finite]
                valid += vals.size
                if vals.size:
                    lo, hi = float(vals.min()), float(vals.max())
                    low = lo if low is None else min(low, lo)
                    high = hi if high is None else max(high, hi)
            bands.append({'band': b, 'finite_valid_pixels': int(valid), 'masked_pixels': int(masked), 'unmasked_nonfinite_pixels': int(nonfinite), 'min': low, 'max': high})
        return {'shape': list(ds.shape), 'crs': str(ds.crs), 'transform': list(ds.transform), 'count': ds.count, 'dtype': list(ds.dtypes), 'nodata': ds.nodata, 'descriptions': list(ds.descriptions), 'grid_matches': grid_ok, 'band_count_matches': ds.count == expected_count, 'bands': bands, 'optical_band_order_from_task_readme': ['B02','B03','B04','B08','B11','B12'] if expected_count == 6 else None, 'optical_scale_from_task_readme': 'reflectance * 10000' if expected_count == 6 else None}

def fetch(asset):
    name = asset['name']
    size, sha = PINS[name]
    final, partial = FILES / name, FILES / (name + '.partial')
    receipt_path = OUT / (name + '.receipt.json')
    rec = {'name': name, 'asset_id': asset['id'], 'url': asset['browser_download_url'], 'expected_size': size, 'expected_sha256': sha, 'started_at': now(), 'events': [], 'status': 'started'}
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if previous['asset_id'] != asset['id'] or previous['expected_sha256'] != sha:
            raise ValueError('Previous receipt asset identity changed; refusing resume')
        rec['events'] = previous['events'] + [{'at': now(), 'action': 'restart', 'previous_status': previous['status']}]
    def event(**kw):
        rec['events'].append({'at': now(), **kw})
        save(receipt_path, rec)
        print(json.dumps({'name': name, **kw}), flush=True)
    try:
        if final.exists():
            if final.stat().st_size != size or digest(final) != sha:
                raise ValueError('Existing final file does not match pins; refusing overwrite')
            event(action='reuse_verified_existing')
        else:
            for attempt in range(1, 7):
                offset = partial.stat().st_size if partial.exists() else 0
                if offset == size:
                    break
                if offset > size:
                    raise ValueError('Partial exceeds expected size; refusing modification')
                headers = {'User-Agent': 'hengzhou-release-evidence/1.0', 'Accept-Encoding': 'identity'}
                if offset:
                    headers['Range'] = f'bytes={offset}-'
                try:
                    req = urllib.request.Request(asset['browser_download_url'], headers=headers)
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        status = resp.status
                        content_range = resp.headers.get('Content-Range', '')
                        if offset:
                            m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', content_range)
                            if status != 206 or not m or int(m[1]) != offset or int(m[3]) != size or int(m[2]) != size - 1:
                                raise ValueError(f'Unsafe resume refused: status={status}, range={content_range!r}')
                        elif status != 200:
                            raise ValueError(f'Unexpected initial status {status}')
                        remaining = size - offset
                        if resp.headers.get('Content-Length') and int(resp.headers['Content-Length']) != remaining:
                            raise ValueError('Content-Length mismatches remaining bytes')
                        event(action='response', attempt=attempt, status=status, offset=offset, content_range=content_range)
                        last = time.monotonic()
                        with partial.open('ab' if offset else 'xb') as f:
                            while True:
                                chunk = resp.read(1024 * 1024)
                                if not chunk:
                                    break
                                if f.tell() + len(chunk) > size:
                                    raise ValueError('Response exceeds pinned size')
                                f.write(chunk)
                                if time.monotonic() - last > 15:
                                    f.flush()
                                    event(action='progress', bytes=f.tell(), percent=round(f.tell() * 100 / size, 2))
                                    last = time.monotonic()
                    if partial.stat().st_size == size:
                        break
                    raise IOError('Short response')
                except Exception as exc:
                    event(action='attempt_failed', attempt=attempt, error=repr(exc), partial_bytes=partial.stat().st_size if partial.exists() else 0)
            actual_size = partial.stat().st_size if partial.exists() else 0
            if actual_size != size:
                raise ValueError(f'Incomplete download: {actual_size}/{size}')
            actual_sha = digest(partial)
            rec['download_sha256'] = actual_sha
            if actual_sha != sha:
                raise ValueError('SHA256 mismatch; partial retained')
            # Link is atomic and cannot overwrite a concurrent successful file.
            os.link(partial, final)
            partial.unlink()
            event(action='download_verified', bytes=size, sha256=actual_sha)
        rec['independent_final_size'] = final.stat().st_size
        rec['independent_final_sha256'] = digest(final)
        if rec['independent_final_sha256'] != sha:
            raise ValueError('Independent final-file SHA256 verification failed')
        rec['raster'] = raster_check(final)
        rec['status'] = 'success' if rec['raster']['grid_matches'] and rec['raster']['band_count_matches'] else 'raster_contract_failed'
    except Exception as exc:
        rec['status'] = 'failed'
        rec['error'] = repr(exc)
    rec['finished_at'] = now()
    save(receipt_path, rec)
    print(json.dumps({'name': name, 'status': rec['status'], 'error': rec.get('error')}), flush=True)
    return rec

def main():
    FILES.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    with urllib.request.urlopen(urllib.request.Request(API, headers={'User-Agent': 'hengzhou-release-evidence/1.0', 'Accept': 'application/vnd.github+json'}), timeout=60) as resp:
        body = resp.read()
        (OUT / f'api-{stamp}.json').write_bytes(body)
        save(OUT / f'api-{stamp}.headers.json', {'url': API, 'fetched_at': now(), 'status': resp.status, 'headers': dict(resp.headers)})
    release = json.loads(body)
    assets = []
    for name, (size, sha) in PINS.items():
        found = [a for a in release['assets'] if a['name'] == name]
        if len(found) != 1:
            raise ValueError(f'{name}: expected exactly one asset')
        a = found[0]
        if a['size'] != size or a.get('digest') not in (None, 'sha256:' + sha):
            raise ValueError(f'{name}: API size/digest mismatch')
        assets.append(a)
    save(OUT / f'manifest-{stamp}.json', {'release_id': release['id'], 'tag': release['tag_name'], 'api_snapshot': f'api-{stamp}.json', 'assets': [{'name': a['name'], 'asset_id': a['id'], 'size': a['size'], 'sha256': PINS[a['name']][1], 'url': a['browser_download_url']} for a in assets]})
    print(json.dumps({'action': 'api_verified', 'release_id': release['id'], 'assets': [{'id': a['id'], 'name': a['name']} for a in assets]}), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(fetch, assets))
    save(OUT / f'report-{stamp}.json', {'created_at': now(), 'api_snapshot': f'api-{stamp}.json', 'results': results})
    return 0 if all(r['status'] == 'success' for r in results) else 1

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT, help='Evidence directory; assets are written under its files/ subdirectory')
    args = parser.parse_args()
    OUT = args.out.resolve()
    FILES = OUT / 'files'
    OUT.mkdir(parents=True, exist_ok=True)
    # Cooperating new runs share this advisory lock; it cannot protect against old script versions.
    with (OUT / '.download.lock').open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another downloader holds this output-directory lock')
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()) + '\n')
        lock.flush()
        raise SystemExit(main())
