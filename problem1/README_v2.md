# problem1 · 修正版数据集 `dataset_v2`

把原来的处理换成"**统一网格 + 数据驱动的坏批次修复 + 保留原始值 + 真实地理面积 +
基于真实 footprint 的空间划分**"，每条修正都有可复现的量化证据，并由一份**独立的验收脚本**
（[acceptance_review_v2.py](acceptance_review_v2.py)，自写双线性重算、用椭球曲率半径独立算面积、
不导入构建器与校验器）交叉核对。

旧的 [`preprocess_checklist.py`](preprocess_checklist.py) 与 [`preprocessed_dataset/`](preprocessed_dataset)
**没有改动**，可对照。

---

## 0. 三条已锁定的评估规则（写在代码里，不只是备注）

| 规则 | 落地方式 |
|---|---|
| **15 个空标签瓦片保留为负样本**，照常计入误报 | [metrics.py](metrics.py) 的 `all` 汇总包含它们；单独给出 `n_empty_truth_tiles`、`empty_tiles_with_any_false_positive`、`empty_tile_predicted_area_km2`。**单瓦片真值面积为 0 时不计算相对面积误差**（`relative=None`），但绝对误差与像元级指标照常统计 |
| **滤波默认关闭**，基线用未滤波数据 | 数据集里 `sar` 是未滤波的原始存储值；[dataset.py](dataset.py) 的 `lee_filter_enl()` **没有默认 ENL**，不传就抛错；`measure_enl()` 负责从同质区给出候选值，必须人工选定并固定后才能做对照 |
| **9 个修复瓦片保留**并维持 `label_repaired=1`，主结果同时报两套 | `evaluate_predictions()` 固定输出 `all` / `exclude_repaired` / `repaired_only` / `repaired_with_truth`，并给出两组差值；差值超过阈值即 `flagged=True`，提示必须单独讨论修复假设 |

评估口径的细节：

```python
from dataset import FloodTiles
from metrics import evaluate_predictions, summary_lines, held_out

ds = FloodTiles('test')                      # 或 held_out() = val+test
rep = evaluate_predictions(preds, ds)        # preds: {tile_id: 0/1 或概率图}
for line in summary_lines(rep):
    print(line)
```

- **像素级指标**（IoU/F1/P/R）在全部瓦片上池化，空标签瓦片贡献的假阳性会被计入。
- **面积指标**同时给 `rel_pooled`（池化：Σ预测面积/Σ真值面积−1）与 `rel_median_abs`
  （逐瓦片绝对值中位数）。**不要用逐瓦片相对误差的算术平均**——真值只有几十个像元的瓦片会让它
  变成几千个百分点。
- `flagged=True` 时按要求单独讨论修复假设，不能只报较好的一组。

---

## 1. 相对原始处理改了什么

| # | 原实现 | 问题（实测） | 修正 |
|---|---|---|---|
| 1 | 假设三套栅格同网格，只对 0001 做对齐演示 | 三套栅格 x 方向偏移 0–0.47 px（≈0–4.3 m） | 统一网格 = **灾前光学网格**，光学 bit-exact 存储，SAR 掩膜双线性、标签最近邻 |
| 2 | 全量 1000 组未对齐 | 旧产物直接训练 = 用错位配对训练 | 全量对齐；`valid` 均值 **0.9995**（旧做法整圈丢边界只能到 0.984） |
| 3 | 标签网格异常被"分辨率差 < 20%"放过 | 9 个瓦片标签与影像错位 | 自动识别并用 SAR 有效区锚定修复，效果用 SAR 水体量化（见 §5） |
| 4 | SAR 全 0 当有效值 | 9 个瓦片左右各 6/7 列 0 填充（29 952 px），会被当成"极暗 = 水" | 边框整列/整行的 0 判 NoData；零散 0（65 个瓦片共 258 px，是真极暗水面）保留 |
| 5 | Lee 滤波烧进数据集 | 用整景方差替噪声方差 → 强度随场景漂移（k 0.13–0.30）；ENL 仅 4.3→5.1，水陆对比度反降 | 数据集**不带滤波**；提供 ENL 口径版本，作为可开关消融 |
| 6 | 面积默认 100 m²/px | 实际 **74.79–75.40 m²/px**（逐瓦片按纬度算），按 100 会高估 33% | 每瓦片记录 `pixel_area_m2` / `tile_area_km2` |
| 7 | 无划分方案 | 瓦片紧邻，随机划分必泄漏 | 见 §6：按真实 footprint 连通分量划分 + 缓冲带 |
| 8 | 标签语义未记录 | `sample_0001_check.json` 写的是 "unconfirmed" | 全量实测确认为**新增淹没**（§4） |

---

## 2. 文件

```
problem1/
├── pipeline_v2.py            # 构建：几何求解、坏批次修复、划分、QC
├── dataset.py                # 训练侧加载器 + ENL 滤波 + ENL 测量 + 面积工具
├── metrics.py                # 评估契约（三条规则在此强制执行）
├── validate_dataset_v2.py    # 20 项独立校验（只读）
├── acceptance_review_v2.py   # 第三方式验收：自写插值/面积/几何，不导入上述模块
├── resplit.py                # 只重算划分，不重建瓦片
├── remake_qc_figure.py       # 只重画几何 QC 图
└── dataset_v2/
    ├── tiles/0001.npz …       # 1000 个瓦片（共 374 MB）
    ├── index.csv              # 每瓦片元数据：footprint、面积、有效比例、修复标记、split
    ├── splits.json            # 划分 id 列表 + 缓冲瓦片 + 每份的特殊瓦片分布
    ├── qc_report.json         # 构建期统计、地理参考检查、修复证据
    └── qc/
        ├── qc_geometry.png    # 修复前后标签 vs SAR
        ├── qc_stats.png       # 标注比例 / 有效比例 / 像元面积
        ├── qc_splits.png      # 空间划分
        ├── split_summary.json
        ├── label_semantics.json
        └── validate_v2.json   # 20 项校验结果
```

---

## 3. 数据格式（每个 `.npz`）

| 字段 | dtype | 形状 | 含义 |
|---|---|---|---|
| `opt` | uint8 | (256, 256, 4) | 灾前光学，**与源文件逐位相同**，未插值 |
| `sar` | float32 | (256, 256) | 灾后 SAR 重采样到光学网格的**原始存储值**（0–255），**未滤波** |
| `label` | uint8 | (256, 256) | 0/1，光学网格上的最近邻重采样 |
| `valid` | bool | (256, 256) | `sar` 与 `label` 都有效的位置 |
| `meta` | str | — | JSON：统一网格、标签映射参数、像元面积、CRS |

严格约定：**`sar` 是 NaN 当且仅当 `valid == False`**；`label` 在无效处恒为 0。

---

## 4. 验收：20 项全部通过

`validate_dataset_v2.py`（不采信构建期断言）与 `acceptance_review_v2.py`（不导入任何本项目模块）
两条独立路径的结果：

| 检查 | 结果 |
|---|---|
| 1000 个瓦片对应 1000 个源目录 | 通过 |
| 光学与源文件逐位相同 | 通过（1000/1000；验收脚本用另一条路径复核） |
| SAR 插值值与独立重算一致 | 最大差 **7.6e-06**（8 bit 量级） |
| 像元面积与独立椭球公式一致 | 最大相对差 **4.9e-07** |
| 标签严格 0/1，无效处不为 1 | 通过 |
| `sar` 为 NaN 恰好等于 `valid == False` | 通过 |
| 每瓦片有效比例 ≥ 0.90 | 通过（最小 0.9453，均值 0.9995） |
| `index.csv` 与元数据一致 | 通过 |
| 划分互斥 / 缓冲不入划分 / 覆盖全部瓦片 | 通过（908 分配 + 92 缓冲 = 1000） |
| **不同划分之间无共享边** | **0 条**（同划分内 1569 条；角点接触 1 处，见 §6） |
| 不同划分之间无面积重叠 | 0 对 |
| 无边界接触的跨划分瓦片保持正间距 | 最小 **2088 m**（约一个瓦片宽） |
| 源栅格确为 pixel-is-area / WGS84 / 正北 | 通过（校验器**自己重读** 3000 个栅格） |
| 标签映射全部落在栅格内或填充带内 | 通过 |
| 标签 = 新增淹没 | P(灾前是水｜标注)=**0.51%**，P(标注｜灾前是水)=**1.48%**，灾前水体占 **6.5%** |
| 修复后与 SAR 水体更吻合 | 5/5 瓦片提升 |

验收脚本还披露两个已知的小量：**2 个像元**在最近邻采样上恰好落在半像元位置（两种实现各选相邻类之一，
无法判定谁对）；标签重采样共改变 **105 617** 个像元（占 6554 万的 0.16%，来自亚像元对齐与修复）。

关键数字：标注占有效像素 **18.99%**；**15** 个空标签瓦片；**9** 个修复瓦片；填充 **29 952** px；
单瓦片面积均值 **4.92 km²**。

> "标签 = 新增淹没"不依赖波段定名：无论第 4 波段是近红外还是短波红外（对水都是低值），
> 标注区在灾前该波段上（150）比一般陆地（108）**更亮**，不可能是已有水面。

---

## 5. 修复证据（9 个批次异常瓦片）

规则：标签实际画在 SAR 有效区（第 6–248 列，243 列）上，但 tiepoint 被写成第 0 列。修复 = 锚回 `[c0, c1]`。

| 瓦片 | 标签像素 | 修复前 IoU | 修复后 IoU |
|---|---|---|---|
| 0038 | 984 | 0.087 | **0.444** |
| 0093 | 204 | 0.026 | **0.128** |
| 0148 | 13 | 0.000 | 0.003 |
| 0200 | 1786 | 0.229 | **0.540** |
| 0404 | 282 | 0.209 | **0.262** |
| 均值 | — | 0.110 | **0.276** |

其余 4 个（0250/0301/0352/0455）标签全 0，无标签可评，但填充列已设为 NoData。

---

## 6. 空间划分（关键：不能用格网索引判断相邻）

**踩过的坑**：瓦片中心落在**两套相差半个瓦片的子网格**上，所以"格网索引相邻"≠"地理相邻"。
第一版用索引相邻做缓冲，验收脚本实测出 **41 条跨划分共享边、82 处角点接触、最小间距 0 m** ——
即真实泄漏。修正为**按真实 footprint 判断边接触**后：**0 条共享边、0 重叠、1 处角点接触**（不共享边界，
已披露），无边界接触的跨划分瓦片最小间距 **2088 m**。

划分规则：footprint 连通分量 → 沿较长轴二分并丢弃边界带作缓冲 → 按"瓦片数 / 空标签 / 修复 /
带标签修复 / 标注占比"五个目标做局部搜索。缓冲带丢弃按**稀有度加权**（带标签修复瓦片权重 200），
避免把评估依赖的瓦片丢进缓冲（早期版本把标签最多的 0038、0200 丢掉了）。

| split | 瓦片 | 空标签 | 修复 | 其中带标签 | 标注占比均值 | 面积 km² |
|---|---|---|---|---|---|---|
| train | 646 | 7 | 2 | 2 | 22.7% | 3176 |
| val | 132 | 2 | 3 | 1 | 12.5% | 648 |
| test | 130 | 2 | 1 | 1 | 10.9% | 641 |
| buffer（不进任何划分） | 92 | 4 | 3 | 1 | 13.9% | 453 |

三份划分都有空标签瓦片（可测空区域误报）与带标签的修复瓦片（可做"排除修复组"的留出对比）。
缓冲 92 个（9.2%）是为空间独立性主动丢弃的，可复现；调 `pipeline_v2.MAX_GROUP` /
`MAX_EMPTY_PER_GROUP` / `MAX_REPAIRED_PER_GROUP` 可换取舍。

---

## 7. 使用

```python
from dataset import FloodTiles, measure_enl, lee_filter_enl, area_km2
from metrics import evaluate_predictions, summary_lines, held_out

ds = FloodTiles('train')
x, y, m, tid = ds.input(0)                     # (256,256,5) float32 in [0,1]
print(ds.stats())

# 只有在明确做滤波对照时，才测量并固定 ENL
rep = measure_enl(ds, ids=ds.ids[:40], size=31)   # 候选同质区与 ENL
enl = 12.5                                        # 人工选定并写进实验记录
xs, ys, ms, _ = ds.input(0, smooth_sar=True, enl=enl)

# 评估：两套结果一次输出
r = evaluate_predictions(preds, FloodTiles('test'))
for line in summary_lines(r):
    print(line)
print('flagged:', r['sensitivity']['flagged'])

t = ds.load(0)
print(area_km2(t['label'], t['meta']['pixel_area_m2']), 'km2')
```

复现：

```powershell
python problem1\pipeline_v2.py build --force   # 重建全部瓦片（约 3 分钟，374 MB）
python problem1\resplit.py                     # 只重算划分
python problem1\validate_dataset_v2.py         # 20 项校验
python problem1\acceptance_review_v2.py        # 第三方式验收
python problem1\metrics.py                     # 评估契约自检（用 sar<50 做机械验证）
```

---

## 8. 仍需你决定 / 已知局限

1. **滤波的 ENL**：目前没有任何"已测得的 ENL"。`measure_enl()` 只给候选值；选定前
   "滤波是否有效"不能当结论，只能当待检验的消融。
2. **带标签的修复瓦片只有 5 个**（0038/0093/0148/0200/0404）。held-out 里的是 0093（204 px）与
   0148（13 px）——都是**小面积**；标签最多的 0038（984 px）与 0200（1786 px）在 train/buffer。
   因此"排除修复组"的留出对比虽可做，但被小面积难度混淆：`metrics.py` 会标 `flagged=True`，
   讨论时要说明它来自"修复假设"还是"小面积本来就难"。
3. **缓冲丢弃 92 个瓦片**（9.2%）：这是空间独立性的代价，已在 `splits.json` 列明，可随时加回训练
   （但会重新引入相邻泄漏）。
4. **1 处跨划分角点接触**：不共享边界，未视为泄漏；若要绝对为零，需要把角点也当连通，代价是更大缓冲。
5. **2 个像元的半像元平局**：最近邻在恰好半像元处不唯一，两种实现各选其一，无法判定真值。
6. **波段语义**：第 4 波段几乎确定是近红外，但四个波段是**逐波段独立拉伸**的显示产品
   （水体在 B1/B2 上反而比陆地亮），NDWI/NDVI 只能当**相对特征**，不能写"NDWI > 0.1 判定水体"。

---

## 9. 修正记录

### 第一轮（相对 `preprocess_checklist.py`）

统一网格、坏批次修复、填充 NoData、去掉烧进数据集的滤波、真实像元面积、划分方案、标签语义
—— 即 §1 的 8 条。

### 第二轮（自查发现 12 处缺陷 + 4 个错数字）

| # | 缺陷 | 修复 |
|---|---|---|
| 1 | `pipeline_v2.py` 被 `Set-Content -Encoding utf8` 写成 BOM + CRLF | 去 BOM、统一 LF（全部 `.py/.md` 已核验） |
| 2 | 重写时丢了 `GTRasterTypeGeoKey` 检查，报告仍输出该字段 | 新增 `georef_problems()`；字段改为带计数的 `georef_checks` |
| 3 | "映射未解决"判据把填充带内越界也判失败 | 改为"越界且不在填充带内"才报 |
| 4 | 校验器 `georef()` 定义却从未调用 | 改为校验器自己重读 3000 个源栅格 |
| 5 | 标签语义用 200 瓦片抽样 | 改为全 1000 瓦片 |
| 6 | `dataset.py` 文档写 3 个返回值，实际 4 个 | 改正 |
| 7 | `to_arrays()` 每瓦片打开 npz 四次 | 改为一次 |
| 8 | 未使用的 `SENSOR_WATER_THRESHOLD` | 删除 |
| 9 | NoData 写成 0，与最暗水面同值 | 加 `include_valid_channel` 开关并注明 |
| 10 | `label_positives_inside_zero_fill` 名不符实 | 改名 `..._any_zero_pixel` |
| 11 | 死变量 `prevec`、`max(...)[::-1]` 反序元组 | 清理 |
| 12 | 校验结果散落在 `problem1/`；`split_summary.json` 重建后丢失 | 统一到 `dataset_v2/qc/`；`split_summary()` 抽成共享函数 |

更正的数字：灾前水体占比 13.2%→**6.5%**；P(灾前是水｜标注) 2.8%→**0.51%**；
P(标注｜灾前是水) 6.1%→**1.48%**；纯 SAR 阈值对新增淹没面积的高估 +62%→**约 +34%**。
另：曾据"5 个瓦片 IoU 恰为 0"推断配对损坏，实为这 5 个瓦片标签全 0。

### 第三轮（验收脚本发现的真错误）

| 缺陷 | 证据 | 修复 |
|---|---|---|
| **划分用格网索引判断相邻，实际存在空间泄漏** | 验收脚本实测 41 条跨划分共享边、82 处角点、最小间距 0 m | 改为按真实 footprint 的边接触建连通分量与缓冲；复测 **0 共享边、0 重叠、最小间距 2088 m** |
| 缓冲带按个数选边，把标签最多的修复瓦片丢掉 | 0038（984 px）与 0200（1786 px）落进缓冲 | 改为按稀有度加权（带标签修复权重 200） |
| 修复瓦片在 held-out 里全为空标签 | 原划分 train 持 5 个带标签修复、held-out 0 个 | 给"带标签修复"设每组件上限并纳入分配目标；现每份都有 1–2 个 |
| 逐瓦片相对误差的算术平均被小面积瓦片主导 | test 上 `rel_mean=10.2` 而池化误差 `rel_pooled=0.07` | 增加 `rel_pooled` 与 `rel_median_abs`，均值仅作参考 |
| `repaired_only` 与"其余瓦片"比较时混入空标签瓦片 | 3 个修复瓦片恰为全空，IoU=0 会被误读成"修复有问题" | 只在**有真值**的瓦片间比较，并单列 `n_repaired_with_truth` |

---

## 10. 上游审计脚本

- [`verify_existing.py`](verify_existing.py) / [`verify_report.json`](verify_report.json)
- [`verify_existing_2.py`](verify_existing_2.py) / [`verify_report2.json`](verify_report2.json)
- [`acceptance_review_v2.py`](acceptance_review_v2.py) / `acceptance_review_v2.json`（第三方式验收）

前两个只读旧产物，复核标签零改动、地理参考保真、9 个批量异常、填充列、滤波强度、真实面积；
第三个不导入本项目模块，独立重算插值、面积与几何。
