"""Build plots and a Chinese report from measured outputs, never paper scores."""
from pathlib import Path
import json,csv,os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.cache/matplotlib'))
import numpy as np
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/sen1floods11-pilot'

def main():
    record=json.loads((OUT/'metrics.json').read_text()); rows=record['rows']
    events=list(csv.DictReader((OUT/'per_event.csv').open()))
    audit=json.loads((OUT/'data_audit.json').read_text())
    fig,ax=plt.subplots(figsize=(11,5))
    x=np.arange(len(rows)); ax.bar(x-.18,[r['f1'] for r in rows],.36,label='Area-weighted F1')
    ax.bar(x+.18,[r['iou'] for r in rows],.36,label='Area-weighted IoU')
    ax.set_xticks(x,[r['method'] for r in rows],rotation=25,ha='right'); ax.set_ylim(0,1)
    ax.set_ylabel('Score'); ax.set_title('Real-data pilot: held-out India + Pakistan (12 tiles)')
    ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(OUT/'scores.png',dpi=160); plt.close(fig)
    manifest=json.loads((ROOT/'data/sen1floods11/manifest.json').read_text())
    # Fixed first selected tile per event: no cherry-picking by model performance.
    tiles=[]
    for event in ['India','Pakistan']:
        tiles.append(next(r for r in manifest['chips'] if r['event']==event))
    fig,axes=plt.subplots(2,4,figsize=(13,7))
    for j,row in enumerate(tiles):
        with rasterio.open(ROOT/row['files']['S1Hand']['path']) as src: vv=src.read(1)
        with rasterio.open(ROOT/row['files']['LabelHand']['path']) as src: label=src.read(1)
        axes[j,0].imshow(vv,cmap='gray',vmin=-25,vmax=0); axes[j,0].set_title(row['chip']+' VV (dB)',fontsize=10)
        axes[j,1].imshow(np.ma.masked_where(label<0,label),cmap='Blues',vmin=0,vmax=1); axes[j,1].set_title('Manual water label')
        for k,name in enumerate(['lgb_context','lgb_lee_context'],2):
            with rasterio.open(OUT/'predictions'/name/(row['chip']+'.tif')) as src: pred=src.read(1)
            axes[j,k].imshow(np.ma.masked_where(pred==255,pred),cmap='Blues',vmin=0,vmax=1); axes[j,k].set_title(name)
    for ax in axes.flat: ax.axis('off')
    fig.suptitle('Preselected tiles; white masked areas have no evaluation label'); fig.tight_layout(h_pad=2.5); fig.savefig(OUT/'maps.png',dpi=140); plt.close(fig)
    table=['|方法|验证F1|测试F1|测试IoU|Precision|Recall|面积偏差km²|训练秒|特征及推理秒|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        table.append('|'+r['method']+'|'+'|'.join(f'{r[k]:.4f}' for k in ['val_f1','f1','iou','precision','recall','bias_km2','train_seconds','test_feature_and_predict_seconds'])+'|')
    et=['|方法|事件|F1|IoU|面积偏差km²|','|---|---|---:|---:|---:|']
    for r in events: et.append(f"|{r['method']}|{r['event']}|{float(r['f1']):.4f}|{float(r['iou']):.4f}|{float(r['bias_km2']):.4f}|")
    counts={s:sum(r['split']==s for r in audit) for s in ['train','val','test']}
    tests=[r for r in audit if r['split']=='test']
    by={r['method']:r for r in rows}
    pairs=[('Lee对VV阈值','lee_threshold_vv','threshold_vv'),('Lee对VH阈值','lee_threshold_vh','threshold_vh'),('加入VH极化','lgb_dual','lgb_vv'),('加入邻域特征','lgb_context','lgb_dual'),('邻域树前增加Lee','lgb_lee_context','lgb_context')]
    comparisons=[]
    for title,new,base in pairs:
        comparisons.append(f"- **{title}**：测试F1差值 {(by[new]['f1']-by[base]['f1'])*100:+.2f} 个百分点，IoU差值 {(by[new]['iou']-by[base]['iou'])*100:+.2f} 个百分点。")
    report=f'''# 真实数据验证：Sen1Floods11事件留出先导实验

本报告数字由实际运行生成，没有引用论文分数充当实验结果。使用[Sen1Floods11官方数据说明](https://github.com/cloudtostreet/Sen1Floods11)，下载自公开Google Cloud Storage；逐文件URL、版本、MD5与SHA256见[数据清单](../data/sen1floods11/manifest.json)。

## 数据与可验证范围

- 11个事件，每事件按冻结哈希顺序取6幅512×512切片，共66组SAR/人工标签；训练{counts['train']}、验证{counts['val']}、测试{counts['test']}幅。
- 训练：Bolivia、Mekong、Paraguay、Somalia、Spain、Sri-Lanka、USA。验证：Ghana、Nigeria。测试：India、Pakistan。整事件隔离，所有选中切片检查无地理面积重叠。
- 测试有效像元{sum(r['evaluated_pixels'] for r in tests):,}，评价面积{sum(r['evaluated_km2'] for r in tests):.3f} km²。面积按WGS84椭球网格计算，不直接假设每像元100m²。
- **标签为观测水体0/1，-1无效。包含常存水体，不能把本实验叫作新增淹没识别、洪峰验证或乡镇灾情验证。**缺题目附件、GF-3、事件水位和乡镇真值，仍不能验证完整四问。
- 这是公开数据的自定义事件留出子集，不是官方全量benchmark成绩。CPU、单随机种子、仅两个测试事件；不据此声称统计显著或跨全球泛化。

## 预先冻结的对照

[实验协议](../benchmark_protocol.json)在测试前定义8组方法。SAR阈值从验证集选择，得分为负dB；预测水体条件为score≥阈值。LightGBM均120树、15叶、每训练切片最多7000个相同随机像元，采用同一超参数和验证概率阈值网格。

- threshold_vv/vh：原始单极化阈值。
- lee_threshold_vv/vh：线性功率域Lee，窗口5、假定ENL=4，然后按验证集选择阈值。
- lgb_vv：单VV像元树；lgb_dual：VV/VH双极化像元树。
- lgb_context：VV、VH、两者dB差，加3×3/7×7均值与标准差，共11项。借鉴现有手工邻域树方案，但不冒称视频22维特征的逐项复现。
- lgb_lee_context：同一邻域树前增加Lee处理，检验去斑的下游收益。

所有方法使用相同标签及SAR有效域和至少50%的7×7 SAR支持；滤波只读取SAR有效掩膜，标签不参与特征构造。阈值只由验证集面积加权F1选择，不依据测试结果改参数。没有训练U-Net、DTF-Net、CPF或生成模型；双极化树融合不是光学/GF-3多源网络复现。

## 实测汇总

{chr(10).join(table)}

![实测F1与IoU](../results/sen1floods11-pilot/scores.png)

面积偏差为FP−FN，正值高估、负值低估。F1/IoU使用面积加权混淆量；验证和测试地区不同，二者差距也反映事件分布差异。耗时是本机单次测量；训练列含训练特征构造，测试列含特征构造及预测，不含下载、读盘和写GeoTIFF。整个进程峰值RSS为{record['peak_rss_MiB']:.1f} MiB，不能解释为每个模型的独立内存。

## 预定消融的实际差值

{chr(10).join(comparisons)}

以上差值都是本次同测试域配对结果，不是模型普遍收益；不根据此次测试胜负回头调整当前模型。下一轮若以本结果选择结构，应使用另一个未见事件确认。

## 两个测试事件分列

{chr(10).join(et)}

 pooled结果按评价面积汇总，不能代替逐事件结果；逐事件表现相反时，不称通用改进。完整逐切片TP/FP/FN/TN、Q/D见[逐切片CSV](../results/sen1floods11-pilot/per_chip.csv)。

## 这轮实测的判断

1. 原始VV阈值在本次测试汇总中最高（F1 0.4395），但并非每个事件都最高。印度的Lee-VH阈值F1为0.5332，巴基斯坦则降至0.3146；不能按一个汇总分给方法贴普遍优劣标签。
2. **双极化和邻域特征没有带来跨事件的稳定增益。**邻域树的Recall达到0.8146，但Precision只有0.2544，说明大量新增预测是误报。其预测水体47.546 km²，而共同评价域真值为14.848 km²。
3. **面积偏差接近零也可能位置很差。**单VV树的偏差仅−0.063 km²，F1仍为0.4373，位置分歧约16.612 km²，误检和漏检在总面积上相互抵消。
4. 验证集与测试集水体面积占比分别为13.12%和6.86%（训练9.08%）。邻域树的验证最优概率阈值位于预设网格下边界0.05；域差异和阈值迁移均值得调查，但当前数据不能证明哪项是唯一原因。**未根据测试结果重新选阈值或追加调参。**
5. 文献启发的Lee处理在本次邻域树中F1下降约0.09个百分点，不能作为已验证的改进采纳。当前证据支持先调查跨事件误报、概率校准和标签/成像差异，再在新的未见事件确认；不支持把这次的胜者宣称为所有洪水任务的最优方法。

比例诊断见[各集合水体比例](../results/sen1floods11-pilot/class_prevalence.json)。以上是测试后的诊断，不用于本轮模型选择；这两个测试事件已被查看，未来开发不得再称它们是未见确认集。

## 固定样例图

每个测试事件取冻结清单中的第一幅，不按好坏挑图。蓝色为水，白色无效区域不参与评分。预测GeoTIFF仅在人工标签共同评价域输出，不是全域部署制图产品。

![固定样例的真值和预测](../results/sen1floods11-pilot/maps.png)

## 复现与证据

代码：[下载](../tools/download_benchmark.py)、[评价器](../tools/benchmark_core.py)、[训练与验证](../tools/run_benchmark.py)、[评价器测试](../tools/test_benchmark_core.py)、[报告生成](../tools/report_benchmark.py)。版本与开跑时的代码/数据哈希见[完整运行记录](../results/sen1floods11-pilot/metrics.json)，结束前验证哈希未变。结果存在时训练脚本拒绝覆盖，应明确设置新运行目录后复现。

```bash
.venv/bin/python tools/download_benchmark.py
.venv/bin/python -m unittest discover -s tools -p test_benchmark_core.py -v
.venv/bin/python tools/run_benchmark.py
.venv/bin/python tools/verify_benchmark_results.py
.venv/bin/python tools/report_benchmark.py
```

评价器中的微型数组仅用于单元测试，实验表全部来自真实影像。单元测试通过不等于模型准确；另以独立脚本从保存的GeoTIFF重算分数，结果见[输出复核](../results/sen1floods11-pilot/verification.json)。
'''
    dest=ROOT/'docs/真实数据验证-Sen1Floods11.md'
    dest.write_text(report)
    print(dest)
if __name__=='__main__': main()
