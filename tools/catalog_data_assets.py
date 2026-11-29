"""Inventory every data-bearing file in the repository and classify it by type.

Two populations are reported because they differ: what exists on disk, and what Git tracks.
This checkout uses sparse-checkout for data/ and problem1/, so those are tracked but absent
locally; generated caches under .gitignore exist on disk but are not in Git.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.git', '.venv', '.cache', '__pycache__', 'node_modules', '.pytest_cache',
             '.ipynb_checkpoints', '.upstream'}

# (type, extensions, path predicates that override)
TYPES = [
    ('official_statement', {'.pdf', '.docx'}),
    ('imagery_raster', {'.tif', '.tiff', '.jp2'}),
    ('array_cache', {'.npz', '.npy', '.pkl', '.joblib'}),
    ('model_weights', {'.txt', '.model', '.bin'}),
    ('tabular_result', {'.csv', '.tsv'}),
    ('receipt_json', {'.json', '.jsonl'}),
    ('figure', {'.png', '.svg', '.jpg', '.jpeg', '.webp'}),
    ('document', {'.md'}),
    ('paper_text', {'.txt'}),
    ('code', {'.py', '.sh', '.tex', '.ipynb'}),
    ('archive', {'.zip', '.tar', '.gz', '.rar', '.7z'}),
    ('environment', {'.lock', '.cfg', '.cls', '.toml', '.yaml', '.yml'}),
    ('build_artifact', {'.aux', '.log', '.toc', '.out', '.synctex'}),
]

SPECIAL = [
    ('contract', lambda p: (p.parts[0] == 'contracts' and p.suffix != '.py')
                 or p.name == 'PAPER_CONTRACT.md'),
    ('paper_pdf', lambda p: p.parts[0] == 'papers' and p.suffix == '.pdf'),
    ('official_statement', lambda p: p.parts[0] == 'templates'),
    ('imagery_raster', lambda p: p.parts[0] == 'problem' and p.suffix in {'.tif', '.tar'}),
]


def classify(path):
    text = str(path).lower()
    if path.suffix.lower() in {'.aux', '.log', '.toc', '.out', '.synctex'}:
        return 'build_artifact'
    for name, pred in SPECIAL:
        if pred(path):
            return name
    if path.suffix.lower() == '.txt':
        # LightGBM dumps its trees as very large .txt files inside result trees;
        # paper text lives only under papers/txt.
        if path.parts[0] == 'papers':
            return 'paper_text'
        if any(k in text for k in ('tree', 'model', 'package', 'expert')):
            return 'model_weights'
        return 'log_or_text'
    if path.suffix.lower() == '.gz':
        return 'tabular_result' if text.endswith('.csv.gz') else 'archive'
    for name, exts in TYPES:
        if path.suffix.lower() in exts:
            return name
    return 'other'


def walk_disk():
    out = {}
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('.git')]
        for name in files:
            p = Path(base) / name
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                st = p.stat()
                out[str(p.relative_to(ROOT))] = (st.st_size, st.st_blocks * 512)
            except OSError:
                continue
    return out


def walk_git():
    import subprocess
    raw = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, capture_output=True, check=True).stdout
    tracked = [x for x in raw.decode('utf-8', 'replace').split('\0') if x]
    ignored = subprocess.run(['git', 'status', '--porcelain', '-z', '--ignored=matching'],
                             cwd=ROOT, capture_output=True, check=True).stdout.decode('utf-8', 'replace')
    return tracked, [e[3:] for e in ignored.split('\0') if e.startswith('!! ')]


def summarise(sizes):
    per = collections.defaultdict(lambda: dict(files=0, bytes=0, allocated=0))
    for path, (size, alloc) in sizes.items():
        kind = classify(Path(path))
        per[kind]['files'] += 1
        per[kind]['bytes'] += size
        per[kind]['allocated'] += alloc
    return per


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', default='results/data-catalog-v1/catalog.json')
    args = ap.parse_args()
    out = ROOT / args.output
    if out.exists():
        raise ValueError('refuse to overwrite')

    disk = walk_disk()
    tracked, ignored = walk_git()
    tracked_set = set(tracked)
    present_tracked = {p: v for p, v in disk.items() if p in tracked_set}
    absent_tracked = sorted(tracked_set - set(disk))
    untracked = {p: v for p, v in disk.items() if p not in tracked_set}

    by_type_disk = summarise(disk)
    by_type_tracked = summarise(present_tracked)

    # largest individual files, to catch anything unexpected
    # duplicate detection among files of the same size above 10 MiB
    by_size = collections.defaultdict(list)
    for path, (size, alloc) in disk.items():
        if size > 10 * 2**20 and alloc >= size * 0.1:
            by_size[size].append(path)
    digests = collections.defaultdict(list)
    for size, paths in by_size.items():
        if len(paths) < 2:
            continue
        for path in paths:
            h = hashlib.sha256()
            with open(ROOT / path, 'rb') as f:
                for b in iter(lambda: f.read(1 << 20), b''):
                    h.update(b)
            digests[(size, h.hexdigest())].append(path)
    duplicate_groups = [dict(bytes=size, mib=round(size / 2**20, 1), copies=len(paths),
                             wasted_mib=round(size * (len(paths) - 1) / 2**20, 1), paths=paths)
                        for (size, _), paths in sorted(digests.items(), key=lambda kv: -kv[0][0])
                        if len(paths) > 1]

    sparse = [dict(path=p, apparent_mib=round(v[0] / 2**20, 1), allocated_mib=round(v[1] / 2**20, 2))
              for p, v in disk.items() if v[0] > 2**20 and v[1] < v[0] * 0.1]
    largest = sorted(((p, v[0]) for p, v in disk.items() if v[1] >= v[0] * 0.1),
                     key=lambda kv: -kv[1])[:15]
    by_top_dir = collections.defaultdict(lambda: dict(files=0, bytes=0))
    for path, (size, alloc) in disk.items():
        top = path.split('/')[0] if '/' in path else '.'
        by_top_dir[top]['files'] += 1
        by_top_dir[top]['bytes'] += size
        by_top_dir[top]['allocated'] = by_top_dir[top].get('allocated', 0) + alloc

    catalogue = dict(
        status='complete',
        root=str(ROOT),
        policy=dict(
            skipped_dirs=sorted(SKIP_DIRS),
            note='sizes are the on-disk byte counts; Git objects are compressed and not counted'),
        totals=dict(disk_files=len(disk),
                    disk_apparent_bytes=sum(v[0] for v in disk.values()),
                    disk_allocated_bytes=sum(v[1] for v in disk.values()),
                    tracked_files=len(tracked), tracked_present=len(present_tracked),
                    tracked_absent=len(absent_tracked), untracked_files=len(untracked),
                    untracked_apparent_bytes=sum(v[0] for v in untracked.values())),
        sparse_files=sparse,
        by_type_disk={k: dict(v, mib=round(v['bytes'] / 2**20, 2)) for k, v in sorted(by_type_disk.items())},
        by_type_tracked={k: dict(v, mib=round(v['bytes'] / 2**20, 2)) for k, v in sorted(by_type_tracked.items())},
        by_top_dir={k: dict(v, mib=round(v['bytes'] / 2**20, 2)) for k, v in
                    sorted(by_top_dir.items(), key=lambda kv: -kv[1]['bytes'])},
        largest_files=[dict(path=p, bytes=s, mib=round(s / 2**20, 2)) for p, s in largest],
        duplicate_groups=duplicate_groups,
        duplicate_wasted_mib=round(sum(g['wasted_mib'] for g in duplicate_groups), 1),
        tracked_but_absent=absent_tracked[:200],
        tracked_but_absent_count=len(absent_tracked),
        ignored_examples=sorted(ignored)[:40],
        ignored_count=len(ignored),
        per_type_examples={k: sorted(p for p in disk if classify(Path(p)) == k)[:6]
                           for k in sorted(by_type_disk)},
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(catalogue, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: catalogue[k] for k in ('totals', 'by_type_disk')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
