# 横州GFM补充产品一致性比较

本目录是新增研究比较，不改已有横州完整流程结果。GFM来自EODC STAC，Sentinel-1驱动、DLR/TUW/LIST ensemble，声明处理版本v4.1.1。输入数据按上游提交`dc8ba0017b90563314bd946565bdc93cf8f45268`树清单逐文件核对Git blob SHA-1及大小，并在各次计算前后绑定SHA-256。

**这些数值是产品间一致性，不是独立地面真值精度。** GFM与SAR候选可能共享Sentinel-1来源；GFM洪水的历史参考水体基线与SAR的7月4日至16日新增暗像元定义不同。20米GFM场景使用nearest重投影到既有10米候选网格，不产生独立的10米观测。

## 7月16日比较

|比较|原始共同域IoU|严格零QA共同域IoU|
|---|---:|---:|
|SAR C1新增暗 vs GFM洪水|0.007010|0.007685|
|SAR C2新增暗 vs GFM洪水|0.016034|0.018056|
|SAR C3新增暗 vs GFM洪水|0.038095|0.046325|
|SAR C1后期候选 vs GFM水体|0.052105|0.051352|
|SAR C2后期候选 vs GFM水体|0.230399|0.231094|
|SAR C3后期候选 vs GFM水体|0.441152|0.459988|

洪水原始共同有效域64,121,291像元，占研究网格99.8872%；严格域16,306,909像元，仅占25.4027%。观察到exclusion非零46,802,910像元、advisory非零2,166,036像元，两类可重叠，不能简单相加。QA缺失为0，scene重叠分类分歧为0。

严格域采用保守分析政策：在任何重叠有效观测中exclusion或advisory非零即排除，QA缺失也排除。逐位官方语义未独立认证，因此不解释具体bit原因；各场景各层值直方图完整保存在报告中。零QA域的结果不是全研究区结果。

证据：[洪水比较报告](jul16-flood/report.json)、[水体比较报告](jul16-water/report.json)。报告含全部2×2计数、分歧覆盖、IoU、Dice、源URL、父S1场景、来源哈希和原始头信息。Dice只称一致性，不称地面真值F1。

## 7月4日至16日产品变化

GFM两日洪水产品共同有效域内，原始域新增33,630像元、退去1,037像元；两日均零QA域新增25,116像元、退去886像元。原始共同域63,600,016像元，严格共同域13,802,790像元（研究区21.5018%）。

|SAR新增暗与GFM产品新增对照|原始IoU|严格零QA IoU|
|---|---:|---:|
|C1|0.005760|0.006887|
|C2|0.013986|0.018855|
|C3|0.036393|0.047002|

这是GFM洪水产品由0到1的变化，不等同于SAR后向散射变化，也不建立事件归因。缺测不得当0，变化只在两日共同有效域计算。

证据：[两日变化报告](jul04-to-jul16-flood-change/report.json)。7月4日单日目录主要用于生成基线；其直接与7月16日SAR的对照显式标记12天时差，不属于同日验证。

## 每日图重建差异保留

[每日图原生网格核验](daily-native-grid-verification.json)发现：在每日图自身的20米UTM网格，用全部场景nearest重建并集，7月4日有556个掩膜像元、17个分类像元不一致；7月16日有91个掩膜像元、61个分类像元不一致。分类差只计双方有效域。原始daily直方图与上游说明一致，洪水面积分别0.7308和3.9900平方公里。

这说明差异不能全部归因于直接10米与先20米再10米的采样路线。warp近似参数、上游裁片或生成流程可能相关，原因尚未认证。源scene和daily均通过固定Git blob身份核验；所有差异保留，未更改数据。当前比较使用scene与配套QA生成的域。

## 复现

```sh
.venv/bin/python tools/compare_hengzhou_gfm.py --config results/hengzhou-supplemental-gfm-v1/jul16-flood-config.json --output NEW_FLOOD_DIR
.venv/bin/python tools/compare_hengzhou_gfm.py --config results/hengzhou-supplemental-gfm-v1/jul16-water-config.json --output NEW_WATER_DIR
.venv/bin/python tools/compare_hengzhou_gfm.py --config results/hengzhou-supplemental-gfm-v1/jul04-flood-config.json --output NEW_PRE_DIR
.venv/bin/python tools/compare_hengzhou_gfm_temporal.py --pre NEW_PRE_DIR --post NEW_FLOOD_DIR --output NEW_CHANGE_DIR
.venv/bin/python -m unittest discover -s tools -p test_compare_hengzhou_gfm.py -v
```

7项测试通过，包括共同有效域手算、QA非零与缺失、NoData不当dry、未知编码拒绝、20米到10米真实VRT端到端与日期偏移、已有目录拒绝覆盖、两日变化四类手算。
