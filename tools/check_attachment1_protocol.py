"""Independent protocol/split guard; no labels or model outputs used."""
import json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def validate(p,s):
    assert p['target'].startswith('Attachment 1 binary label')
    rows=s['tiles']; assert len(rows)==1000
    assert sorted(r['id'] for r in rows)==list(range(1001,2001))
    assert {r['split'] for r in rows}=={'train','val','test','buffer'}
    assert all(sum(r['split']==k for r in rows)>50 for k in ('train','val','test'))
    active=[r for r in rows if r['split']!='buffer']
    for i,a in enumerate(active):
        for b in active[i+1:]:
            if a['split']==b['split']:continue
            l1,d1,r1,u1=a['bounds'];l2,d2,r2,u2=b['bounds']
            dx=max(l1-r2,l2-r1,0);dy=max(d1-u2,d2-u1,0)
            assert math.hypot(dx,dy)>=.02, f'spatial leakage {a["id"]}/{b["id"]}'
    for layer in ('sar','optical'):
        seen={}
        for r in active:
            h=r['files'][layer]['sha256']
            assert seen.setdefault(h,r['split'])==r['split'],'duplicate input crosses split'
    assert p['samples_per_train_tile']==512 and p['seed']==20261128
    assert len(p['models'])==6 and len(set(p['models']))==6
    assert s['archive_members_verified']==3000
    return True
if __name__=='__main__':
    validate(json.loads((ROOT/'attachment1_protocol.json').read_text()),json.loads((ROOT/'problem/data/attachment1/split.json').read_text()))
    print('PASS: 1000 IDs, nonempty splits, cross-split gap >=0.02 degrees, no input duplicate leakage')
