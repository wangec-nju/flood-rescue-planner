# 2026 APMCM Problem A：官方材料与数据字典

官方材料已归档。题目、附件原包与模板的大小和SHA-256见[材料清单](../MATERIALS.csv)。旧训练实验的[冻结协议](../archive/legacy-attachment1-search/protocols/attachment1_protocol.json)仅作历史审计，不再作为当前主线。**本页已按第二次独立审计更正，旧版“标签就是灾后水体”“903/985”“所有配准偏移小于1像元”的结论不再采用。**

## 官方题目

[题目PDF](statement/2026_APMCM_Problem_A.pdf)共5页，[提取文本](derived-text/problem-a.txt)可检索。五问分别为：附件淹没识别与面积误差评价；多源融合及强度分级；横州市2026年7月6日前后应用；区域灾情评估；救援优化与建议信。Q2–Q5允许自行补充公开影像和参考资料，须明确来源、时间、处理及假设。

题目第3页要求关注新增淹没面积，但附件说明仅写“对应标签”，没有标签制作规范。不能由题目目标倒推每个标签像元的具体语义。横州市的“17个乡镇”不是题目明确给出的条件。

## 归档与索引

- [原始训练附件](data/attachment1/raw/Attachment1_Model_Training_Dataset.tar)：397,041,664字节；保留作溯源。
- [光学影像](data/attachment1/tiles/optical)、[SAR影像](data/attachment1/tiles/sar)、[标签](data/attachment1/tiles/labels)：各1000个TIF，编号1001–2000，3000个文件逐字节哈希与tar内成员一致。
- [冻结空间划分与全部输入哈希](data/attachment1/split.json)：无标签分层，按几何位置确定。
- [第二版审计](data/attachment1/audit-v2.json)、[逐瓦片完整仿射审计](data/attachment1/metadata-v2.csv)：当前数据判断依据。
- [原始瓦片索引](data/attachment1/tile_index.csv)保留；其中空间范围是SAR包围盒，不能替代标签的完整仿射变换。
- [第一版审计](data/attachment1/audit.json)为历史产物，其中配对统计、NoData说明和标签语义已经被第二版更正。

## 实测数据字典

| 项目 | 核实结果 |
|---|---|
| 规模 | 1000组三元组，全部256×256，EPSG:4326 |
| 光学 | 4个uint8存储通道，值0–255；文件名含s2。物理波段映射、拉伸方式和采集日期未知 |
| 光学显示解释 | 全部标为red/green/blue/alpha，但第四通道有显著纹理，非恒定透明度；该标记不足以确定物理含义，也不足以删掉第四通道 |
| SAR | 1个uint8通道，值0–255；文件名含gf3_hh。不能直接把DN数值当物理dB，也不能证明上游从未做过定标或对数变换 |
| 标签 | 实际值只有0/1；466幅未声明NoData，534幅声明255，但没有出现255像元 |
| 全零标签 | 15幅；保留为提供的负标签，尚无标注质量资料证明其是否有漏标 |
| 正类比例 | 中位3.755%，均值18.993%，25幅高于99.5% |
| 空间覆盖 | 东西两处区域、4个空间簇；经度112.688–116.934°E，纬度28.410–29.297°N。无法据此判断是否同一事件 |
| 官方划分 | 无train/validation/test划分，无影像日期/标注说明文件 |

第四通道的65,536,000个像元中，1,916,450个为0，983个为255，其余为1–254。因此本轮忽略隐式alpha掩膜，以影像足迹、有限值和显式NoData定义输入有效域；四通道只作经验DN特征，不计算NDWI/NDVI。

## 完整几何检查

9幅标签横向像元尺度约为7.9119×10⁻⁵°，而输入影像为8.333×10⁻⁵°，累计到右边界约差13个输入像元：

`1038, 1093, 1148, 1200, 1250, 1301, 1352, 1404, 1455`

原审计只比较左上角原点，遗漏了尺度差异。究竟是标签地理头错误，还是需要地理重采样，现有资料不能最终裁定；不能依据测试标签得分选择“修复”。本轮保持原文件不变，输入按标签地理网格双线性重采样，9幅只作敏感性分析，主测试统计排除它们。正常瓦片也按同一坐标规则处理。

光学、SAR各自没有实面积重叠瓦片；标签存在极薄边缘交叠，最大约占单瓦片面积0.0453%。空间留出另设缓冲，跨划分足迹至少间隔0.02°。这降低邻近泄漏，但不是经自相关分析证明的事件独立性。

## 标签统计与语义边界

正确配对后，**965/985**个同时包含0和1的瓦片，其标签内SAR平均DN更低。原903是分别删除缺失组后zip错位导致。合并像元加权均值为标签内39.603、标签外124.484；45.02/118.14则是不同瓦片集合的等权均值，两者不能混用。

低DN相关性和[样例1001](samples/sample_1001_river_and_fields.png)只能提示水体解释，不能确定标签是“新增淹没”还是“全部灾后水体”。[样例1488](samples/sample_1488_fully_flooded_fields.png)正类65467/65536，仍有69个0；旧图标题“all 1”不准确，且图中RGB顺序是未验证显示组合。

**本轮结果统一称“对附件提供标签的识别与正类面积误差”。** 从同一数据估计灾前水体后再减标签，不能自动成为独立新增淹没真值。后者仍需标注政策或外部人工核查。

## 复现

```bash
.venv/bin/python tools/verify_materials.py
.venv/bin/python tools/inspect_attachment1.py
.venv/bin/python -m unittest discover -s tools -p test_attachment1_protocol.py -v
.venv/bin/python tools/run_attachment1.py --validate-only
# 正式实验默认拒绝覆盖已有非空输出目录；复现使用新的目录
.venv/bin/python tools/run_attachment1.py --output results/attachment1-reproduction
```

第二版审计由[独立审计脚本](../tools/inspect_attachment1.py)生成。旧[审计脚本](../tools/audit_attachment1.py)保留用于追溯，其结果不再作为标签语义、配准或配对比较依据。与视频方案的关系见[核对说明](../docs/官方A题与附件核对.md)。
