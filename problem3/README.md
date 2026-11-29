# Problem 3 · 横州暴雨积水识别

完整报告见 [`REPORT.md`](REPORT.md)。本文件只说明怎么跑。

## 结论摘要

2026-07-05/06 横州遭遇全区大暴雨（48h 148–310 mm，均值 224 mm），7 天后仍存在
**57.4 km² 滞留积水**（净新增约 46 km²），成因为**暴雨积水（pluvial flooding）**，非河流漫堤。
同期 Copernicus GFM（SAR 业务产品）只给出 **3.99 km²**，与本文结果重叠 **2.7%**。

## 管线顺序

```powershell
cd problem3
python p3_signal.py     # 1. SAR 可行性检验 → 结论：SAR 对这场洪水失效
python p3_optical.py    # 2. 光学变化检测（旧数据，10 m）→ results/p3_optical/
python p3_flood_map.py  # 3. 正式出图与面积 → results/p3_flood/（57.4 km²）
python p3_rebuild.py    # 4. 用新下载波段重算 MNDWI（20 m，含跨 UTM 带重投影）
python p3_compare.py    # 5. 新旧对比 + 与 GFM 对比
python p3_shape.py      # 6. 形状与连通性检验（判定洪水 vs 农田）
python p3_cloud.py      # 7. 云遮蔽分层
```

**必须按顺序**：第 3 步读第 2 步写出的 `.npy`，第 5、6 步读第 3 步的掩膜。
中间数组（`*.npy`）没有入库——单个 MNDWI 网格 257 MB，全部按顺序跑一遍约 15 分钟即可重建。

## 数据要求

| 数据 | 位置 | 在仓库里？ |
|---|---|---|
| 横州 43 个文件（S1 八期、S2 灾中/灾后、Landsat、occ/wc、路网） | `data/hengzhou/` | ✅ |
| `s2_pre_mosaic.tif`、`static_dem/slope/hand.tif` | Release `hengzhou-v1` | ❌ 需下载后放入 `data/hengzhou/` |
| 新增下载（07-03/05/08/10/08-09/08-12 的 B03/B08/B11/SCL，90 景） | `hengzhou1/catalog_search_2026/` | ❌ 本地 |
| GFM 逐日洪水面 | 同上 `gfm_daily/` | ❌ 本地 |

`p3_common.py` 用向上查找的方式定位数据目录，工作副本（`APMCM/problem3/`）和仓库内
（`APMCM/flood-rescue-planner/problem3/`）都能跑；找不到 `catalog_search_2026` 时
`p3_rebuild.py` 与 `p3_compare.py` 会报错，其余脚本不受影响。

## 三个容易踩的坑

1. **编码**：S2 指数 = `(存储值 − 101)/100`（不是 `存储值/100 − 101`，写错会让所有指数偏 −100，
   表现为"水体面积恰好为 0"）；S1 = `存储值/5 − 35` dB；0 一律为无数据。
2. **BOA offset**：这批裁剪产品**不要减 −1000**。减了会让 55–78% 的绿波段变负，物理上不可能。
3. **跨 UTM 带**：`48QZK/48QZL` 在 zone 48N，`49Q*` 在 zone 49N，直接拼接会错位数公里，
   必须先重投影到统一的 EPSG:32649 网格。

## 结果文件

| 目录 | 内容 |
|---|---|
| `results/p3_flood/` | `results.json`（面积、HAND 分布、地物构成、约束逐步作用）、`fig_flood_map.png` |
| `results/p3_compare/` | `compare.json`（新旧对比、GFM 重叠、MNDWI 分层识别率） |
| `results/p3_shape/` | `shape_connectivity.json`（5390 个连通块、田块尺度、距水系距离） |
| `results/p3_signal/` | `signal.json`（SAR 空对照检验） |
| `results/p3_optical/` | `optical.json`（各期水体面积） |
| `results/p3_rebuild/` | `rebuild_stats.json`（重算后的各期统计） |
| `results/p3_rain/` | `rainfall.json`（ERA5 逐时降水、5 点位 48h 累计） |

## 关键局限（写论文时必须保留）

1. **峰值时刻（07-05/06）云量 100%，无任何光学观测**——最大淹没面积其实未知；
2. **07-13 有 31.1% 的 AOI 不可观测**，未观测不等于无洪水；
3. **07-03 晴空只覆盖本文图面积的 11%**，"11 km² 灾前已有水"这个修正样本很小；
4. **降水为 ERA5 再分析**（约 9 km 网格），非雨量站，定量精度有限；
5. **无淹没真值**，GFM 亦非真值。
