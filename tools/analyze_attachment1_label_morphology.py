"""Label boundary support for interpreting the post-hoc error geometry."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import distance_transform_edt
from run_attachment1 import read_tile
ROOT=Path(__file__).resolve().parents[1]
def main():
    split=json.loads((ROOT/'problem/data/attachment1/split.json').read_text())
    protocol=json.loads((ROOT/'attachment1_protocol.json').read_text())
    totals={r:{'positive_km2':0.,'positive_within2px_of_negative_km2':0.,'negative_km2':0.,'negative_within2px_of_positive_km2':0.} for r in ('east','west')}
    for row in split['tiles']:
        if row['split']!='test' or row['id'] in protocol['primary_test_exclude_ids']:continue
        _,_,y,v,a,_,_=read_tile(ROOT,row);pos=y==1;neg=~pos
        dn=distance_transform_edt(pos) if neg.any() else np.full(y.shape,np.inf)
        dp=distance_transform_edt(neg) if pos.any() else np.full(y.shape,np.inf)
        t=totals[row['region']]
        for name,mask in [('positive_km2',pos),('positive_within2px_of_negative_km2',pos&(dn<=2)),('negative_km2',neg),('negative_within2px_of_positive_km2',neg&(dp<=2))]:t[name]+=float(a[v&mask].sum()/1e6)
    for t in totals.values():
        t['positive_boundary_fraction']=t['positive_within2px_of_negative_km2']/t['positive_km2']
        t['negative_boundary_fraction']=t['negative_within2px_of_positive_km2']/t['negative_km2']
    out=ROOT/'results/attachment1-error-geometry/morphology.json';assert not out.exists()
    out.write_text(json.dumps({'description':'Label-shape denominator check, not geophysical land-cover attribution','regions':totals},indent=2)+'\n')
    print(json.dumps(totals,indent=2))
if __name__=='__main__':main()
