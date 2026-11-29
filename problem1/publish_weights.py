"""Publish the mainline model weights as a GitHub release asset.

`.pt` files are gitignored, so the release is the only durable channel for a deliverable of this
size. This was learned the hard way: the first 22-channel run saved only out-of-fold
probabilities, so when the model was finally needed for the Hengzhou transfer it had to be
retrained because no weights existed anywhere -- not in the working tree, not in git history, not
in a release.

Usage:
    python problem1/publish_weights.py --tag unet22-v1

Requires a token in GH_TOKEN with repo scope. The script never prints the token.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

import requests

ROOT = Path(__file__).resolve().parent
REPO = 'wangec-nju/flood-rescue-planner'
DIR = ROOT / 'results' / 'q2_unet22'


def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='unet22-v1')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    tok = os.environ.get('GH_TOKEN')
    if not tok:
        sys.exit('GH_TOKEN not set')
    h = {'Authorization': 'Bearer ' + tok, 'Accept': 'application/vnd.github+json'}

    weights = sorted(DIR.glob('model_fold*.pt'))
    if len(weights) != 5:
        sys.exit(f'expected 5 fold weights, found {len(weights)}: {[w.name for w in weights]}')

    meta = json.loads((DIR / 'results.json').read_text(encoding='utf-8'))
    manifest = {
        'model': '22-channel U-Net, base48, depth4',
        'protocol': meta.get('protocol'),
        'five_fold_oof': {'iou_mean': meta['iou_mean'], 'iou_sd': meta['iou_sd'],
                          'f1_mean': meta['f1_mean'], 'f1_sd': meta['f1_sd'],
                          'per_fold': [{'fold': r['fold'], 'iou': r['test_iou'],
                                        'f1': r['test_f1']} for r in meta['per_fold']]},
        'channels': 'problem1/channels22.py NAMES22 (6 optical, 4 S1, 2 GF-3, 10 priors)',
        'input': '(1, 22, 256, 256) float32, values as produced by channels22.build',
        'state_dict': 'float16 tensors, load with {k: v.float() for k, v in sd.items()}',
        'threshold': 0.5,
        'weights': [{'file': w.name, 'bytes': w.stat().st_size, 'sha256': sha256(w)}
                    for w in weights],
    }
    (DIR / 'WEIGHTS_MANIFEST.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print('manifest written; sha256:')
    for w in manifest['weights']:
        print(f"  {w['file']:20s} {w['bytes']/1e6:6.1f} MB  {w['sha256'][:16]}…")

    if a.dry_run:
        print('dry run, nothing uploaded')
        return

    body = (f"Mainline 22-channel U-Net weights, five folds.\n\n"
            f"OOF IoU {meta['iou_mean']:.4f} +/- {meta['iou_sd']:.4f}, "
            f"F1 {meta['f1_mean']:.4f}.\n\n"
            f"Load with the channel builder in `problem1/channels22.py`; the manifest carries "
            f"SHA256 for each fold file. Threshold 0.5.\n")
    r = requests.post(f'https://api.github.com/repos/{REPO}/releases', headers=h, json={
        'tag_name': a.tag, 'name': f'Mainline U-Net weights ({a.tag})',
        'body': body, 'draft': False, 'prerelease': False}, timeout=60)
    if r.status_code not in (200, 201):
        if r.status_code == 422:
            print('release already exists, reusing')
            r = requests.get(f'https://api.github.com/repos/{REPO}/releases/tags/{a.tag}',
                             headers=h, timeout=60)
        else:
            sys.exit(f'release create failed {r.status_code}: {r.text[:200]}')
    rel = r.json()
    up = rel['upload_url'].split('{')[0]
    print(f"release {rel['tag_name']} id={rel['id']}")

    for p in [DIR / 'WEIGHTS_MANIFEST.json'] + weights:
        with p.open('rb') as f:
            rr = requests.post(f'{up}?name={p.name}',
                               headers={**h, 'Content-Type': 'application/octet-stream'},
                               data=f, timeout=3600)
        ok = rr.status_code in (200, 201)
        print(f"  {'ok ' if ok else 'ERR'} {p.name:24s} {p.stat().st_size/1e6:7.1f} MB"
              + ('' if ok else f'  {rr.status_code} {rr.text[:120]}'))
    print(f'done: https://github.com/{REPO}/releases/tag/{a.tag}')


if __name__ == '__main__':
    main()
