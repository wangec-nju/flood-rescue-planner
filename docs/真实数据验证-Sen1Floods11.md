# 真实数据验证：Sen1Floods11事件留出先导实验

本报告数字由实际运行生成，没有引用论文分数充当实验结果。使用[Sen1Floods11官方数据说明](https://github.com/cloudtostreet/Sen1Floods11)，下载自公开Google Cloud Storage；逐文件URL、版本、MD5与SHA256见[数据清单](../data/sen1floods11/manifest.json)。

## 数据与可验证范围

- 11个事件，每事件按冻结哈希顺序取6幅512×512切片，共66组SAR/人工标签；训练42、验证12、测试12幅。
- 训练：Bolivia、Mekong、Paraguay、Somalia、Spain、Sri-Lanka、USA。验证：Ghana、Nigeria。测试：India、Pakistan。整事件隔离，所有选中切片检查无地理面积重叠。
- 测试有效像元2,476,848，评价面积216.523 km²。面积按WGS84椭球网格计算，不直接假设每像元100m²。
- **标签为观测水体0/1，-1无效。包含常存水体，不能把本实验叫作新增淹没识别、洪峰验证或乡镇灾情验证。**缺题目附件、GF-3、事件水位和乡镇真值，仍不能验证完整四问。
- 这是公开数据的自定义事件留出子集，不是官方全量benchmark成绩。CPU、单随机种子、仅两个测试事件；不据此声称统计显著或跨全球泛化。

## 预先冻结的对照

[实验协议](../archive/legacy-attachment1-search/protocols/benchmark_protocol.json)在测试前定义8组方法。SAR阈值从验证集选择，得分为负dB；预测水体条件为score≥阈值。LightGBM均120树、15叶、每训练切片最多7000个相同随机像元，采用同一超参数和验证概率阈值网格。

- threshold_vv/vh：原始单极化阈值。
- lee_threshold_vv/vh：线性功率域Lee，窗口5、假定ENL=4，然后按验证集选择阈值。
- lgb_vv：单VV像元树；lgb_dual：VV/VH双极化像元树。
- lgb_context：VV、VH、两者dB差，加3×3/7×7均值与标准差，共11项。借鉴现有手工邻域树方案，但不冒称视频22维特征的逐项复现。
- lgb_lee_context：同一邻域树前增加Lee处理，检验去斑的下游收益。

所有方法使用相同标签及SAR有效域和至少50%的7×7 SAR支持；滤波只读取SAR有效掩膜，标签不参与特征构造。阈值只由验证集面积加权F1选择，不依据测试结果改参数。没有训练U-Net、DTF-Net、CPF或生成模型；双极化树融合不是光学/GF-3多源网络复现。

## 实测汇总

|方法|验证F1|测试F1|测试IoU|Precision|Recall|面积偏差km²|训练秒|特征及推理秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|threshold_vv|0.6531|0.4395|0.2816|0.4499|0.4295|-0.6743|0.0000|0.0016|
|threshold_vh|0.6708|0.4196|0.2655|0.3167|0.6216|14.2940|0.0000|0.0018|
|lee_threshold_vv|0.6996|0.4331|0.2764|0.4005|0.4715|2.6327|0.0000|0.4871|
|lee_threshold_vh|0.7243|0.4078|0.2561|0.2842|0.7216|22.8529|0.0000|0.4902|
|lgb_vv|0.6537|0.4373|0.2798|0.4382|0.4363|-0.0628|0.5147|1.7391|
|lgb_dual|0.6872|0.4176|0.2639|0.3089|0.6447|16.1458|0.5690|1.5076|
|lgb_context|0.7557|0.3877|0.2405|0.2544|0.8146|32.6985|2.8625|2.2404|
|lgb_lee_context|0.7553|0.3868|0.2397|0.2534|0.8164|32.9896|4.2626|2.5913|

![实测F1与IoU](../results/sen1floods11-pilot/scores.png)

面积偏差为FP−FN，正值高估、负值低估。F1/IoU使用面积加权混淆量；验证和测试地区不同，二者差距也反映事件分布差异。耗时是本机单次测量；训练列含训练特征构造，测试列含特征构造及预测，不含下载、读盘和写GeoTIFF。整个进程峰值RSS为529.3 MiB，不能解释为每个模型的独立内存。

## 预定消融的实际差值

- **Lee对VV阈值**：测试F1差值 -0.64 个百分点，IoU差值 -0.52 个百分点。
- **Lee对VH阈值**：测试F1差值 -1.19 个百分点，IoU差值 -0.94 个百分点。
- **加入VH极化**：测试F1差值 -1.96 个百分点，IoU差值 -1.59 个百分点。
- **加入邻域特征**：测试F1差值 -3.00 个百分点，IoU差值 -2.35 个百分点。
- **邻域树前增加Lee**：测试F1差值 -0.09 个百分点，IoU差值 -0.07 个百分点。

以上差值都是本次同测试域配对结果，不是模型普遍收益；不根据此次测试胜负回头调整当前模型。下一轮若以本结果选择结构，应使用另一个未见事件确认。

## 两个测试事件分列

|方法|事件|F1|IoU|面积偏差km²|
|---|---|---:|---:|---:|
|threshold_vv|India|0.3433|0.2072|-4.4799|
|threshold_vv|Pakistan|0.5339|0.3641|3.8056|
|threshold_vh|India|0.4862|0.3212|0.7882|
|threshold_vh|Pakistan|0.3659|0.2239|13.5058|
|lee_threshold_vv|India|0.3796|0.2342|-3.6890|
|lee_threshold_vv|Pakistan|0.4804|0.3162|6.3217|
|lee_threshold_vh|India|0.5332|0.3635|3.5394|
|lee_threshold_vh|Pakistan|0.3146|0.1866|19.3135|
|lgb_vv|India|0.3471|0.2100|-4.2026|
|lgb_vv|Pakistan|0.5254|0.3563|4.1398|
|lgb_dual|India|0.4906|0.3251|1.7973|
|lgb_dual|Pakistan|0.3578|0.2179|14.3485|
|lgb_context|India|0.5088|0.3412|9.0251|
|lgb_context|Pakistan|0.2899|0.1695|23.6734|
|lgb_lee_context|India|0.5158|0.3475|8.6185|
|lgb_lee_context|Pakistan|0.2861|0.1669|24.3711|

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
