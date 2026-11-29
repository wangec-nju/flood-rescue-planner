"""Download a deterministic event-held-out pilot, before examining labels."""
from pathlib import Path
import urllib.request, urllib.parse, json, hashlib, concurrent.futures, time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sen1floods11'
PREFIX='v1.1/data/flood_events/HandLabeled/'
def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=90) as r: return r.read()
        except Exception:
            if attempt==2: raise
            time.sleep(1+attempt)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    objects=[]; token=''
    while True:
        query={'prefix':PREFIX,'maxResults':1000}
        if token: query['pageToken']=token
        d=json.loads(get('https://storage.googleapis.com/storage/v1/b/sen1floods11/o?'+urllib.parse.urlencode(query)))
        objects.extend(d.get('items',[])); token=d.get('nextPageToken','')
        if not token: break
    (OUT/'remote_inventory.json').write_text(json.dumps(objects,indent=2))
    lookup={Path(o['name']).name:o for o in objects}
    labels=[o for o in objects if o['name'].endswith('_LabelHand.tif')]
    if not labels: raise RuntimeError('No manual labels: '+str(list(lookup)[:20]))
    events=sorted({Path(o['name']).name.split('_')[0] for o in labels})
    # Predeclared hash assigns whole events; no label statistics are used.
    order=sorted(events,key=lambda e:hashlib.sha256(('20261128:'+e).encode()).hexdigest())
    mapping={e:('test' if i<2 else 'val' if i<4 else 'train') for i,e in enumerate(order)}
    selected=[]
    for event in events:
        pool=[o for o in labels if Path(o['name']).name.startswith(event+'_')]
        pool.sort(key=lambda o:hashlib.sha256(('20261128:'+o['name']).encode()).hexdigest())
        for obj in pool[:6]:
            chip=Path(obj['name']).name.removesuffix('_LabelHand.tif')
            selected.append({'chip':chip,'event':event,'split':mapping[event], 'files':{}})
    protocol={'dataset':'Sen1Floods11 v1.1 HandLabeled','target':'observed water, NOT newly flooded land',
              'seed':20261128,'selection':'first six chips per event by SHA256(seed:remote_label_path)',
              'event_order':order,'event_splits':mapping,'chips':selected}
    path=OUT/'manifest.json'
    if path.exists():
        old=json.loads(path.read_text())
        assert [(r['chip'],r['split']) for r in old['chips']]==[(r['chip'],r['split']) for r in selected]
    (OUT/'frozen_selection.json').write_text(json.dumps(protocol,indent=2))
    print('FROZEN',mapping,'chips',len(selected),flush=True)
    def download(row,layer):
        name=row['chip']+'_'+layer+'.tif'; obj=lookup[name]
        url='https://storage.googleapis.com/sen1floods11/'+obj['name']+'?generation='+obj['generation']
        dest=OUT/layer/name; dest.parent.mkdir(exist_ok=True)
        if not dest.exists() or dest.stat().st_size!=int(obj['size']):
            b=get(url)
            if len(b)!=int(obj['size']): raise ValueError('Size mismatch '+name)
            dest.write_bytes(b)
        b=dest.read_bytes()
        import base64
        assert base64.b64encode(hashlib.md5(b).digest()).decode()==obj['md5Hash'],name
        return row['chip'],layer,{'path':str(dest.relative_to(ROOT)), 'url':url,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'gcs_md5':obj['md5Hash']}
    rows={r['chip']:r for r in selected}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futures=[ex.submit(download,r,layer) for r in selected for layer in ['S1Hand','LabelHand']]
        for i,f in enumerate(concurrent.futures.as_completed(futures),1):
            chip,layer,info=f.result(); rows[chip]['files'][layer]=info
            print(i,len(futures),chip,layer,flush=True)
    path.write_text(json.dumps(protocol,indent=2))
    print('COMPLETE',len(selected),'chips',sum(f['bytes'] for r in selected for f in r['files'].values()),'bytes',flush=True)
if __name__=='__main__': main()
