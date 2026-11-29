"""Upload the four oversized Hengzhou files to release hengzhou-v1.

The release already exists (created by the previous attempt); only the asset uploads failed,
because passing a file object to urllib made Python fall back to chunked transfer and GitHub
answered 400 Bad Content-Length. requests streams a file object with a correct Content-Length,
so that is used here.
"""
import subprocess
import sys
from pathlib import Path
import requests

OWNER_REPO = 'wangec-nju/flood-rescue-planner'
TAG = 'hengzhou-v1'
SRC = Path(__file__).resolve().parent.parent / 'hengzhou1' / '支撑材料' / 'work' / 'hz'
FILES = ['s2_pre_mosaic.tif', 'static_slope.tif', 'static_hand.tif', 'static_dem.tif']
API = 'https://api.github.com'
UPLOAD = 'https://uploads.github.com'


def token():
    p = subprocess.run(['git', 'credential', 'fill'],
                       input='protocol=https\nhost=github.com\n\n',
                       capture_output=True, text=True,
                       cwd=str(Path(__file__).resolve().parent))
    for line in p.stdout.splitlines():
        if line.startswith('password='):
            return line.split('=', 1)[1].strip()
    raise SystemExit('no credential: ' + p.stderr[:200])


def main():
    tok = token()
    h = {'Authorization': f'Bearer {tok}', 'Accept': 'application/vnd.github+json',
         'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'flood-rescue-planner'}

    r = requests.get(f'{API}/repos/{OWNER_REPO}/releases/tags/{TAG}', headers=h, timeout=60)
    if r.status_code != 200:
        raise SystemExit(f'no release {TAG}: {r.status_code} {r.text[:200]}')
    rel = r.json()
    rel_id = rel['id']
    upload_url = rel['upload_url'].split('{')[0]
    have = {a['name']: a['size'] for a in rel.get('assets', [])}
    print(f'release {rel_id}, existing assets: {have or "none"}', flush=True)

    for name in FILES:
        p = SRC / name
        size = p.stat().st_size
        if have.get(name) == size:
            print(f'  {name}: already uploaded, skip', flush=True)
            continue
        # remove a partial upload of the same name, if any
        for a in rel.get('assets', []):
            if a['name'] == name:
                requests.delete(f'{API}/repos/{OWNER_REPO}/releases/assets/{a["id"]}',
                                headers=h, timeout=60)
                print(f'  deleted stale asset {name}', flush=True)
        print(f'  uploading {name} ({size/1e6:.0f} MB) ...', flush=True)
        up = dict(h); up['Content-Type'] = 'application/octet-stream'
        with p.open('rb') as f:
            rr = requests.post(f'{upload_url}?name={name}', headers=up, data=f, timeout=3600)
        if rr.status_code >= 300:
            print(f'    FAILED {rr.status_code}: {rr.text[:300]}', flush=True)
        else:
            j = rr.json()
            print(f'    ok  {j["size"]/1e6:.0f} MB', flush=True)

    r = requests.get(f'{API}/repos/{OWNER_REPO}/releases/tags/{TAG}', headers=h, timeout=60)
    rel = r.json()
    print('\nfinal assets:', flush=True)
    for a in rel.get('assets', []):
        print(f'  {a["name"]:24s} {a["size"]/1e6:7.0f} MB  {a["browser_download_url"]}', flush=True)
    print(f'\nrelease page: {rel["html_url"]}', flush=True)


if __name__ == '__main__':
    main()
