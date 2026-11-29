"""Render verified Q1 land-cover error-area results without modifying predictions."""
import argparse,csv,hashlib,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ZH={0:'地类缺测',10:'乔木覆盖',20:'灌木',30:'草地',40:'耕地',50:'建成区',60:'裸地或稀疏植被',70:'冰雪',80:'永久水体',90:'草本湿地',95:'红树林',100:'苔藓地衣'}
EN={0:'Unclassified',10:'Tree cover',20:'Shrubland',30:'Grassland',40:'Cropland',50:'Built-up',60:'Bare / sparse vegetation',70:'Snow / ice',80:'Permanent water',90:'Herbaceous wetland',95:'Mangroves',100:'Moss / lichen'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readcsv(p):
 out=[]
 for row in csv.DictReader(Path(p).open()):
  for k,v in row.items():
   if k not in ('region','class_name','metric'):row[k]=None if v=='' else float(v)
  out.append(row)
 return out

def verify_receipt(root,run):
 v=run/'independent-verification.json';receipt=json.loads(v.read_text());assert receipt['status']=='passed'
 required={str(p.relative_to(root)) for p in (run/'analysis/report.json',run/'analysis/class-scenarios.csv',run/'analysis/shift-ranges.csv',run/'analysis/bootstrap.csv',run/'predictions-manifest.json',root/'tools/verify_attachment1_landcover_area.py')}
 assert required.issubset(receipt['source_sha256']), 'incomplete independent receipt'
 for name,expected in receipt['source_sha256'].items():
  bound=(root/name).resolve();assert bound.is_relative_to(root) and sha(bound)==expected, 'stale independent receipt: '+name
 return v

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();run=ROOT/a.run;out=ROOT/a.output
 assert not out.exists();v=verify_receipt(ROOT,run)
 source=run/'analysis/class-scenarios.csv';reportpath=run/'analysis/report.json';rangepath=run/'analysis/shift-ranges.csv';bootpath=run/'analysis/bootstrap.csv'
 bindings={str(p.relative_to(ROOT)):sha(p) for p in (source,reportpath,rangepath,bootpath,v,Path(__file__))}
 report=json.loads(reportpath.read_text());rows=readcsv(source);ranges=readcsv(rangepath);boots=readcsv(bootpath)
 base=[r for r in rows if r['region']=='all' and r['dx']==r['dy']==0];shown=sorted((r for r in base if r['evaluated_m2']>0),key=lambda r:r['gross_error_m2'],reverse=True)
 y=np.arange(len(shown));names=[EN[int(r['class_code'])] for r in shown];fp=np.array([r['fp_m2']/1e6 for r in shown]);fn=np.array([r['fn_m2']/1e6 for r in shown])
 out.mkdir(parents=True);plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(1,2,figsize=(14,7),gridspec_kw={'width_ratios':[1.25,1]})
 ax=axes[0];ax.barh(y,fp,color='#c65332',label='FP: area over-counted');ax.barh(y,-fn,color='#3676ad',label='FN: area missed');ax.scatter(fp-fn,y,color='#242d37',marker='D',s=30,label='Net area bias',zorder=3);ax.axvline(0,color='#888',lw=.7);ax.set(yticks=y,yticklabels=names,xlabel='Area contribution (km²)',title='A. FP and FN can cancel');ax.invert_yaxis();ax.legend(loc='lower right',fontsize=9)
 ax=axes[1];h=.34
 ax.barh(y-h/2,[100*r['fpr'] if r['fpr'] is not None else 0 for r in shown],height=h,color='#c65332',label='FPR = FP / reference negatives')
 ax.barh(y+h/2,[100*r['fnr'] if r['fnr'] is not None else 0 for r in shown],height=h,color='#3676ad',label='FNR = FN / reference positives')
 for i,r in enumerate(shown):
  for key,yy,color in (('fpr',i-h/2,'#c65332'),('fnr',i+h/2,'#3676ad')):
   if r[key] is None:ax.text(.3,yy,'N/A',va='center',fontsize=8,color=color)
 ax.set(yticks=y,yticklabels=names,xlabel='Area-weighted error rate (%)',title='B. Different denominators');ax.invert_yaxis();ax.legend(loc='lower right',fontsize=9)
 s=report['summary']['all'];fig.suptitle('Fixed LightGBM · land-cover stratified area errors',fontsize=17)
 fig.text(.5,.065,f"146 seen development tiles | FP {s['fp_m2']/1e6:.4f} km² | FN {s['fn_m2']/1e6:.4f} km² | Net {s['signed_bias_m2']/1e6:+.4f} km²",ha='center',fontsize=11)
 fig.text(.5,.025,'WorldCover 2021 v200 (ESA, CC BY 4.0); attachment label-1 reference. Seen development data, not verified flood area.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.10,1,.93));fig.savefig(out/'landcover-area-errors.png',dpi=180);fig.savefig(out/'landcover-area-errors.svg');plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(14,7))
 rr={int(r['class_code']):r for r in ranges if r['region']=='all'}
 ax=axes[0]
 for i,r in enumerate(shown):
  q=rr[int(r['class_code'])];ax.plot([q['signed_bias_m2_min']/1e6,q['signed_bias_m2_max']/1e6],[i,i],color='#48785c',lw=4);ax.scatter(r['signed_bias_m2']/1e6,i,color='black',s=25,zorder=3)
 ax.set(yticks=y,yticklabels=names,xlabel='Class net area bias (km²)',title='A. Nine fixed alignment shifts');ax.axvline(0,color='#aaa',lw=.7);ax.invert_yaxis()
 ax=axes[1];ci={int(r['class_code']):r for r in boots if r['region']=='all' and r['metric']=='bias_km2_per_100km2'}
 for i,r in enumerate(shown):
  q=ci[int(r['class_code'])]
  if q['lower_2_5'] is not None:ax.plot([q['lower_2_5'],q['upper_97_5']],[i,i],color='#79648e',lw=4)
  ax.scatter(r['bias_km2_per_100km2'],i,color='black',s=25,zorder=3)
 ax.set(yticks=y,yticklabels=names,xlabel='Net bias (km² per 100 km² of class)',title='B. Conditional spatial bootstrap');ax.axvline(0,color='#aaa',lw=.7);ax.invert_yaxis()
 fig.suptitle('Alignment sensitivity and spatial variation are different',fontsize=16)
 fig.text(.5,.06,'Left: discrete ±1 WorldCover-cell shifts, not a confidence interval. Right: 2,000 stratified block resamples (6 east / 8 west).',ha='center',fontsize=9)
 fig.text(.5,.025,'No refitting; neither panel quantifies land-cover map error or cross-event generalization.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.1,1,.93));fig.savefig(out/'landcover-sensitivity.png',dpi=180);fig.savefig(out/'landcover-sensitivity.svg');plt.close(fig)
 cn=[]
 for r in base:
  cn.append({'地类码':int(r['class_code']),'土地覆盖':ZH[int(r['class_code'])],'覆盖面积_km2':r['evaluated_m2']/1e6,'参考正类面积_km2':r['reference_m2']/1e6,'预测正类面积_km2':r['predicted_m2']/1e6,'误检FP_km2':r['fp_m2']/1e6,'漏检FN_km2':r['fn_m2']/1e6,'净偏差_km2':r['signed_bias_m2']/1e6,'空间错分面积_km2':r['gross_error_m2']/1e6,'数量分歧Q_km2':abs(r['signed_bias_m2'])/1e6,'分配分歧D_km2':(r['gross_error_m2']-abs(r['signed_bias_m2']))/1e6,'误检率FPR_百分比':None if r['fpr'] is None else r['fpr']*100,'漏检率FNR_百分比':None if r['fnr'] is None else r['fnr']*100,'占全部FP_百分比':None if r['fp_share_of_region'] is None else r['fp_share_of_region']*100,'占全部FN_百分比':None if r['fn_share_of_region'] is None else r['fn_share_of_region']*100,'切片支持数':int(r['tile_support']),'空间块支持数':int(r['block_support'])})
 with (out/'分土地覆盖面积误差.csv').open('x',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(cn[0]));w.writeheader();w.writerows(cn)
 for n,h in bindings.items():assert sha(ROOT/n)==h
 summary={'status':'complete','inputs_sha256':bindings,'summary':report['summary'],'class_summary':cn,'attribution':'© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium','source_url':'https://esa-worldcover.org/en/data-access','landcover_doi':'https://doi.org/10.5281/zenodo.7254221','files_sha256':{str(p.relative_to(out)):sha(p) for p in out.iterdir() if p.is_file()}}
 (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 print(out)
if __name__=='__main__':main()
