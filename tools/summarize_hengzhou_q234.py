"""Publish already computed Q2-Q4 numbers and research-grid plots; no inference."""
import argparse,collections,csv,gzip,hashlib,json,os,shutil
from pathlib import Path
import numpy as np

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True);a=ap.parse_args();r=a.run_dir.resolve();o=a.output_dir.resolve()
 paths=[r/'execution-receipt.json',r/'q23/report.json',r/'q23/region_scenarios.csv',r/'population-on-unvalidated-candidates.json',r/'population-on-unvalidated-candidates.grid-1km.csv',r/'q4/report.json',r/'road-samples/road_sample_candidates.json',r/'candidates/diagnostics.json']
 before={str(p):sha(p) for p in paths};execution,q,pop,q4=[json.loads(p.read_text()) for p in [paths[0],paths[1],paths[3],paths[5]]]
 if execution['status']!='completed_unvalidated':raise ValueError('full execution must have completed')
 stages={Path(s['artifact']).resolve():s for s in execution['stages'] if s.get('artifact')}
 for p in (paths[1],paths[3],paths[5],paths[6],paths[7]):
  stage=stages.get(p)
  if not stage or stage['status']!='passed' or stage['returncode']!=0 or stage['artifact_sha256']!=before[str(p)]:raise ValueError('execution/report binding failed: '+str(p))
 if sha(paths[2])!=q['tables']['region_scenarios.csv']['sha256']:raise ValueError('Q23 table changed')
 if sha(paths[4])!=pop['research_grid']['csv_sha256']:raise ValueError('population table changed')
 o.mkdir(parents=True,exist_ok=False)
 for name in ('unit_scores.csv','indicator_table.csv'):
  src=r/'q4'/name;before[str(src)]=sha(src)
  if before[str(src)]!=q4['outputs'][name]:raise ValueError('Q4 table changed')
  with src.open('rb') as f,(o/(name+'.gz')).open('xb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as compressed:shutil.copyfileobj(f,compressed,8*1024*1024)
 mappings={m['sha256']:m for m in pop['maps']};summary=[]
 for label,s in q['scenarios'].items():
  c=s['counts'];m=mappings[s.get('input_sha256',s.get('output_sha256'))]
  summary.append(dict(scenario=label,common_valid_km2=c['observed_area_km2'],coverage=c['coverage'],new_candidate_km2=c['new_area_km2'],retreat_candidate_km2=c['retreat_area_km2'],net_candidate_km2=c['net_area_km2'],known_support_new_candidate_people=m['known_new_candidate_people'],population_map_id=m['map_id'],unvalidated=True))
 with (o/'scenario-summary.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 rows=list(csv.DictReader(paths[2].open()));prows=list(csv.DictReader(paths[4].open()));h1={}
 for row in rows:
  k=row['scenario'];h1.setdefault(k,collections.Counter());h1[k][row['h1_conditional_level'] or 'coverage_uncertain']+=1
 with (o/'h1-level-counts.csv').open('x',newline='') as f:
  w=csv.writer(f);w.writerow(['scenario','conditional_level','units'])
  for k,counts in h1.items():
   for level,n in counts.items():w.writerow([k,level,n])
 os.environ.setdefault('MPLCONFIGDIR',str(Path.cwd()/'.cache/matplotlib'))
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.colors import LogNorm
 shape=(int(np.ceil(q['grid']['H']/100)),int(np.ceil(q['grid']['W']/100)))
 def blank():return np.full(shape,np.nan)
 def ij(cell):return int(cell[1:4]),int(cell[5:8])
 areas={k:blank() for k in ('C2','O13','fusion_consensus')};cover=blank();people=blank();support=blank()
 for row in rows:
  k=row['scenario'];i,j=ij(row['region_id'])
  if k in areas and float(row['observed_pixels'])>0:areas[k][i,j]=float(row['new_area_km2'])
  if k=='O13':cover[i,j]=100*float(row['coverage'])
 mid=next(s['population_map_id'] for s in summary if s['scenario']=='O13')
 for row in prows:
  i,j=ij(row['cell_id']);support[i,j]=100*float(row['population_coverage_fraction']);v=row[mid+'_known_new_candidate_people'];people[i,j]=float(v) if v else np.nan
 people[cover==0]=np.nan
 x=np.minimum(q['grid']['x0']+np.arange(shape[1]+1)*1000,q['grid']['x1'])/1000;y=np.maximum(q['grid']['y1']-np.arange(shape[0]+1)*1000,q['grid']['y0'])/1000
 fig,axes=plt.subplots(2,3,figsize=(18,12),layout='constrained');fig.suptitle('Q2-Q4 | UNVALIDATED candidates and model population\n1-km research grid; not administrative townships or confirmed disaster victims',fontsize=16)
 panels=[(areas['C2'],'SAR new-dark: 4 to 16 July','Observed candidate km2 (log color)','YlOrRd',LogNorm(1e-4,1)),(areas['O13'],'Optical gain: supplied baseline to 13 July','Observed candidate km2 (log color)','YlOrRd',LogNorm(1e-4,1)),(areas['fusion_consensus'],'New-candidate evidence intersection','Observed candidate km2 (log color)','YlOrRd',LogNorm(1e-4,1)),(people,'Model people in optical-gain candidates','Known-support estimated people (log color)','viridis',LogNorm(1,max(1.01,np.nanmax(people)))),(support,'Population source support','% of full grid-cell area','Blues',None),(cover,'Optical baseline / 13 July common coverage','% of full grid-cell area','Blues',None)]
 for ax,(v,title,unit,color,norm) in zip(axes.flat,panels):
  cmap=plt.get_cmap(color).copy();cmap.set_bad('#999999');cmap.set_under('#f5f5f0');v=v.copy()
  if norm is not None:v[(v==0)&np.isfinite(v)]=norm.vmin/10
  im=ax.pcolormesh(x,y,np.ma.masked_invalid(v),cmap=cmap,norm=norm,shading='flat',**({'vmin':0,'vmax':100} if norm is None else {}));ax.set_aspect('equal');ax.set_title(title,fontsize=11);ax.set_xlabel('Easting / km (EPSG:32649)');ax.set_ylabel('Northing / km');fig.colorbar(im,ax=ax,shrink=.8,label=unit)
 fig.supxlabel('Gray = no observed/support data. Partial-cell values cover only the observed subset. Missing population is never filled with zero.\nBaseline DOY94 dominates (April4 if calendar2026); intersection/union are evidence scenarios, not confidence bounds.',fontsize=10)
 fig.savefig(o/'overview.png',dpi=180);plt.close(fig)
 total_known=pop['maps'][0]['known_observed_candidate_people']+pop['maps'][0]['known_observed_noncandidate_people']+pop['maps'][0]['known_unknown_classification_people']
 coverage=pop['target']['known_population_support_area_m2']/pop['target']['roi_area_m2']
 def link(p):return os.path.relpath(p,o)
 def fmt(v):return '—' if v is None else f'{v:,.4f}'
 lines=['# 横州Q2—Q4真实数据运行结果','', '**计算链已经在实际数据上执行。下面是未独立认证为洪灾的候选及模型人口结果，不能当作官方灾情或救援人数。**','',f'研究矩形为EPSG:32649、10米格网，投影面积{q["grid_projected_km2"]:,.4f}km²，划分为{q["region_definition"]["region_count"]}个最多1km×1km研究单元；边缘按实际面积。这里没有把矩形或格网当作横州市行政范围或乡镇。','', '## 真实结果','', '| 情景 | 共同有效域km² | 新增候选km² | 退水候选km² | 净增候选km² | 新增候选内模型人口* |','|---|---:|---:|---:|---:|---:|']
 for s in summary:lines.append('| '+ ' | '.join([s['scenario'],fmt(s['common_valid_km2']),fmt(s['new_candidate_km2']),fmt(s['retreat_candidate_km2']),fmt(s['net_candidate_km2']),f'{s["known_support_new_candidate_people"]:,.1f}'])+' |')
 lines+=['','*人口只统计人口栅格有效支持与候选范围真实相交部分，假设每个原人口格内均匀分布，属于WorldPop模型估计；不同情景不能相加作为去重人数。C1/C2/C3为三组SAR阈值，O13/O25为同一光学基线至7月13/25日。融合交并仅限两图共同观测域，且SAR与光学后期相差3天；它们不是洪水真值的置信区间。','', '光学有效基线约95.34%的日序为94；若采用2026年日历，则是4月4日，与7月6日相隔93天。光学增减可能含季节变化。原始影像的独立场景ID、轨道和日期认证仍不足。各情景有效域不同，跨日期比较必须使用共同域；不能直接相减不同覆盖下的总水面积。','', '## Q2：融合与参考分级','', '已计算共同观测域的新增证据交集/并集、独有候选及未观测范围，并按固定H1研究规则I=(A/S)ln(1+A/1km²)、0.01/0.05/0.15边界生成格网等级。等号归较低级；完整观测且新增为0才记0级，缺测保留可能等级和覆盖界。该等级未校准为业务灾情标准。', '',f'[七情景格网面积与H1](<{link(r/"q23/region_scenarios.csv")}>) · [等级数量](h1-level-counts.csv) · [融合一致性格网](<{link(r/"q23/region_fusion_agreement.csv")}>)','', '原固定LightGBM没有重训或替换。原附件DN、SAR极化和分区专家契约与横州数据不一致，本次没有冒充已完成原权重直接迁移；这里的真实目标区结果是可核验的阈值/指数诊断。','', '## Q3：两期变化与情景敏感性','', '已分开输出持续候选、新增、退水、可为负的净增，并检查新增−退水=净增。三SAR阈值与两光学后期分别比较原生域及家族共同域；八个SAR采样日期的时序不被称为真实洪峰。DEM、HAND、坡度仅用于描述光学新增候选分层，没有在缺水位和水动力资料时捏造洪水深度。','',f'[情景敏感性](<{link(r/"q23/region_sensitivity.csv")}>) · [光学与地形报告](<{link(r/"optical-baseline/report.json")}>) · [时序诊断](<{link(r/"candidates/diagnostics.json")}>)','', '## Q4：人口叠加与完整评价接口','',f'ROI内有有效人口数据的模型人数合计{total_known:,.3f}，ROI外源格分摊人数{pop["maps"][0]["outside_roi_known_people"]:,.3f}；不能把全文件人口直接当作ROI或市域人口。人口有效支持只覆盖矩形面积的{coverage:.2%}，其余缺测没有填0。人口与10米格网按投影多边形交面积守恒分配，未把人数双线性放大。','',f'已生成{q4["unit_scenario_count"]:,}条单元—情景记录、七指标明细及Q5接口。当前正式可评分条数为{q4["formally_scored_count"]}：缺少完整建筑、医院、避难设施、受影响道路长度资料及预先冻结的锚点，许多单元也存在覆盖不足。完整七项评分严格保留NA，不重分缺项权重。路段采样点命中只是候选重叠与定位敏感性，不能冒充受淹长度或断路。','', '评分代码已经实现固定锚TOPSIS、加权和、并列名次区间及21组权重情景；五个完整七指标的明确合成单元已实际运行并用独立公式核对，未混入横州实测。提供真实完整外部暴露长表及有来源的固定锚配置后，可直接调用同一Q4程序。','',f'[人口格网表](<{link(paths[4])}>) · [正式分数与缺口](unit_scores.csv.gz) · [指标表](indicator_table.csv.gz) · [权重稳定性](<{link(r/"q4/weight_stability.csv")}>) · [Q5接口](<{link(r/"q4/q5_interface.csv")}>)','', '## 图与复现','', '![候选与人口支持图](overview.png)','',f'[全链执行记录](<{link(paths[0])}>) · [结果数字CSV](scenario-summary.csv) · [汇总来源校验](summary-provenance.json)','', '从项目根运行以下命令，输出目录必须不存在；旧结果不覆盖。原始Git数据与四个Release附件须先备齐，缺固定提交元数据时显式添加`--fetch-source-metadata`。','', '```bash','.venv/bin/python tools/run_hengzhou_q234.py \\','  --repo . --data-dir data/hengzhou \\','  --release-dir results/hengzhou-upstream/release-hengzhou-v1-root \\','  --population data/hengzhou/hengzhou_worldpop_2026_100m.tif \\','  --out results/my-new-q234-run','```','', '独立数值核验能证明部分数学与空间实现一致，不能替代目标区参考标签、灾情调查或实际人口/设施运行验证。']
 # Render shell continuations as one literal backslash.
 lines=[s[:-2]+'\\' if s.endswith('\\\\') else s for s in lines]
 diag=json.loads(paths[7].read_text());threshold_text='；'.join(f'{k}: VV≤{v[0]} dB且VH≤{v[1]} dB' for k,v in diag['thresholds_db'].items())
 lines+=['','## 固定诊断口径','',threshold_text+'。光学规则为MNDWI>0且NDWI>0，并保留质量与缺测掩膜。这些参数不是通过横州参考标签调优得到的。']
 road=json.loads(paths[6].read_text());roadrows=[]
 for item in road['rasters']:
  for name,metric in item['metrics'].items():
   b=metric['baseline_counts'];hits=[x['counts']['edges_with_candidate_hit'] for x in metric['scenarios']]
   roadrows.append(dict(map=Path(item['path']).name,metric=name,edge_hits_no_shift=b['edges_with_candidate_hit'],edge_hits_min_9shifts=min(hits),edge_hits_max_9shifts=max(hits),edges_without_samples=b['edges_without_samples'],edges_partial_coverage=b['edges_partial_coverage'],edges_without_observations=b['edges_no_observations_nonempty']))
 with (o/'road-sampling-summary.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(roadrows[0]));w.writeheader();w.writerows(roadrows)
 lines+=['','## 路网采样诊断','', '下列数量是路段采样点命中候选的路段数，并非封路数量。偏移范围来自九种±1像元平移，不是概率区间。164条没有采样点的路段始终保留未知。','', '| 图 | 采样口径 | 原定位命中路段 | 九种偏移最少—最多 |','|---|---|---:|---:|']
 for row in roadrows:lines.append(f'| {row["map"]} | {row["metric"]} | {row["edge_hits_no_shift"]} | {row["edge_hits_min_9shifts"]}—{row["edge_hits_max_9shifts"]} |')
 lines+=['','[路网诊断CSV](road-sampling-summary.csv)；没有根据上述点数估算受淹道路长度。']
 (o/'README.md').write_text('\n'.join(lines)+'\n')
 if any(sha(Path(p))!=v for p,v in before.items()):raise ValueError('summary inputs changed')
 receipt={'status':'derived_from_completed_real_run','source_sha256':before,'tool_sha256':sha(__file__),'new_flood_inference_performed':False,'outputs_sha256':{p.name:sha(p) for p in o.iterdir() if p.is_file()}}
 (o/'summary-provenance.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n');print(o)
if __name__=='__main__':main()
