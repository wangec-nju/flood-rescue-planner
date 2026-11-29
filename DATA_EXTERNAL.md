# 外部数据清单与核验结果

本文件记录横州和附件切片的外部数据来源、本地位置与核验结果。

## 0. 横州数据入口

GitHub 上的横州文件已按观测影像、静态图层、人口与医疗设施、路网、模型预测、GFM 对照和场景目录分类。目录说明、编码和读取示例见 [横州数据索引](data/hengzhou/README.md)，新增影像的时间窗与覆盖核验见 [补充检索记录](data/hengzhou/catalogs/2026-06_to_08/README.md)。

4 个大文件仍由 [`hengzhou-v1` Release](https://github.com/wangec-nju/flood-rescue-planner/releases/tag/hengzhou-v1) 提供。下载后保留原文件名：

- `s2_pre_mosaic.tif` 放入 `data/hengzhou/observations/sentinel2/support_package/`。
- `static_dem.tif`、`static_slope.tif`、`static_hand.tif` 放入 `data/hengzhou/reference/static/`。

## 1 目录位置

| 内容 | 位置（相对工作区根目录） | 体积 | 是否入库 |
|---|---|---|---|
| 横州全套（S1/S2/Landsat/静态层/路网） | `hengzhou1/支撑材料/work/hz/` | 2.38 GB，47 个数据文件 | ❌ |
| 附件切片外部图层 + S1 | `支撑材料_扩展数据1_附件切片/支撑材料/work/cache/` | 0.89 GB（npz 666 MB + npy 250 MB） | ❌ |
| 竞赛原始附件 1 | `paired_dataset/` | 0.37 GB，3000 个文件 | ❌ |
| 官方赛题 | `2026 APMCM Problems/` | 0.90 GB | ❌ |

缺失：支撑材料**主包**（`code/`、`plot/`）。README 引用的 `common.py`、`p2_build_ext.py`、
`p3_download_s1.py`、`p4_roadgraph.py` **我们都没有**，只有数据与说明。
好在其说明把编码规则写全了，可据此重写（本文 §2 即整理自该说明与实测）。

---

## 2 附件切片：外部图层与 Sentinel-1

### 2.1 `att1_ext_raw.npz` —— 5 个静态图层（可用）

`(1000, 256, 256)` float32，键名与实测值域：

| 键 | 含义 | 实测范围 | 中位数 |
|---|---|---|---|
| `dem` | 高程 (m, Copernicus GLO-30) | 4.38 – 949.76 | 26.07 |
| `slope` | 坡度 (°) | 0 – 55.70 | 1.89 |
| `hand` | HAND 相对河网高度 (m) | 0 – 583.34 | 1.97 |
| `occ` | JRC 地表水出现频率 (%, 1984–2021) | 0 – 99.99 | 0.00（p95 = 89.5，双峰） |
| `wc` | ESA WorldCover 2021 类别 | 10/30/40/50/60/80/90 | 40 |

**一致性核验（抽样 6 个瓦片 + 每 20 个瓦片统计）**：`occ > 50` 与 `wc == 80`（水体）
重叠率 57%–100%；`HAND ≤ 0.01` 的比例随地形变化 0.6%–69%（0701 号瓦片 JRC 水体 97.9%、
HAND=0 占 69.3%，符合"河网附近"的预期）。→ **这些图层与瓦片网格是对齐的，可直接用。**

**用途**：`hand` 与 `occ` 正是区分"新增淹没"与"常年水体"的物理依据，
对应问题一残余的漏检问题（当前 U-Net 召回 0.814、软面积误差 +0.2%）。

### 2.2 `att1_s1.npy` —— Sentinel-1 四通道（⚠ 时间不匹配，需先验证）

`(1000, 4, 256, 256)` uint8，通道顺序 **灾前 VV、灾前 VH、灾后 VV、灾后 VH**，
存储值 = `(dB + 35) × 5`，`0` 为无数据。实测 100% 有效。

| 通道 | 中位数 | 陆地−水体 d′ |
|---|---|---|
| 灾前 VV | −9.8 dB | 0.36 |
| 灾前 VH | −16.2 dB | 0.42 |
| 灾后 VV | −9.0 dB | 0.59 |
| 灾后 VH | −15.4 dB | **0.64** |

**问题：可分性远弱于我们已有的 GF3 HH（d′ = 1.93），且与 GF3 的相关性只有 0.13。**

说明文档记录的时相是：灾前 2019-12～2020-02 多期中值、**灾后 2020-07-15/18**。
而横州案例是 **2026-07**。也就是说：

- 附件切片来自**2020 年**的一场洪水，横州是 **2026 年** —— 跨年 + 跨传感器；
- 这组 S1 很可能与我们标注所依据的那次 GF3 过境**不是同一时刻**，直接当"灾后影像"会掉坑。

**使用前必须先做的验证**（按优先级）：
1. 用 `occ`/`wc` 检验 S1 变化是否落在常年水体之外（时间不匹配时会出现大面积"假变化"）；
2. 做消融：把 S1 通道加入问题一模型，在 **val** 上比较 IoU/软面积，无提升就不采用；
3. 灾前 VH 不依赖洪水时刻，可作为"常年水体"的辅助证据，风险低于灾后通道。

---

## 3 横州研究区（问题三，数据已齐）

### 3.1 网格

`grid.json`：

```json
{"crs": "EPSG:32649", "x0": 272290.0, "y0": 2486780.0,
 "x1": 359050.0, "y1": 2560770.0, "W": 8676, "H": 7399}
```

10 m 分辨率、86.76 × 73.99 km ≈ **6420 km²**。所有栅格都是 deflate 压缩的 GeoTIFF，
像素尺度 (10, 10)，左上角对应 `(x0, y1)`。

### 3.2 清单

| 文件 | 数量 | 内容与编码 |
|---|---|---|
| `s1_<日期>_vv.tif`、`s1_<日期>_vh.tif` | 16 | Sentinel-1 RTC γ⁰，uint8，`(dB+35)×5`，0 = 无数据。8 期：2026-05-22 / 06-03 / 06-15 / 06-27 / 07-04 / 07-16 / 07-28 / 08-09（每 12 天） |
| `s2_pre_mosaic.tif` | 1 | 灾前 S2 L2A 晴空合成，**6 波段 B02/B03/B04/B08/B11/B12**，uint16，`反射率×10000`，2026-04-01～07-03 |
| `s2_pre_doy.tif` | 1 | 各像元的成像日序（uint16，实测 0–151，0 占 0.3% = 无覆盖） |
| `s2_<日期>_<图幅>.tif` | 14 | 灾中/灾后 S2，3 波段 **MNDWI、NDWI、SCL**，`指数×100+101`，0 = 无覆盖。日期 2026-07-12 / 07-13 / 07-25；图幅 48QZK/48QZL/49QBE/49QBF/49QCE/49QCF |
| `ls_<日期>_<行列号>.tif` | 8 | Landsat 8/9 C2 L2，3 波段 **MNDWI、NDWI、QA**；QA：1 陆地 / 2 水体 / 3 云 / 0 无覆盖。日期 2026-07-09 / 07-10 / 07-17 / 07-18 |
| `static_dem.tif` / `_slope` / `_hand` / `_occ` / `_wc` | 5 | 同 §2.1 的定义，整幅 |
| `roadgraph.pkl` | 1 | OSM 路网图，含各路段用于取值的栅格采样点（问题四/五用） |
| `grid.json` | 1 | 见 §3.1 |

**关键点**：灾前合成含 **B11/B12 短波红外** → **横州可以算 MNDWI**（附件 1 缺 SWIR 所以算不了）。
灾中/灾后 S2 与 Landsat 都已**预先算好 MNDWI/NDWI**，并用 `(+101)` 偏移把负指数搬进无符号整型。

### 3.3 时间线（2026 洪水）

```
05-22  06-03  06-15  06-27  07-04 | 07-06 洪水 | 07-09~18 Landsat | 07-12/13 灾中 S2
                                  | 07-16 S1   | 07-25 灾后 S2   | 07-28  08-09 S1
```

S1 有 8 期 → 可以算"淹没增量 − 消退量 = 净增量"，也可以做时序一致性检查，
不必依赖单期阈值。

---

## 4 读取方式

```python
import json, pickle
import numpy as np
import tifffile as tf

# 附件切片的静态图层
ext = np.load('支撑材料_扩展数据1_附件切片/支撑材料/work/cache/att1_ext_raw.npz')
tid = '0001'
i = 0                                    # 瓦片序号（与 dataset_v2/tiles 的排序一致）
dem, hand, occ = ext['dem'][i], ext['hand'][i], ext['occ'][i]

# 附件切片的 S1（存储值 -> dB）
s1 = np.load('支撑材料_扩展数据1_附件切片/支撑材料/work/cache/att1_s1.npy', mmap_mode='r')
vv_post = np.where(s1[i, 2] > 0, s1[i, 2] / 5.0 - 35.0, np.nan)

# 横州
g = json.load(open('hengzhou1/支撑材料/work/hz/grid.json'))
s1v = tf.imread('hengzhou1/支撑材料/work/hz/s1_2026-07-16_vv.tif')
vv_db = np.where(s1v > 0, s1v / 5.0 - 35.0, np.nan)

mndwi = tf.imread('hengzhou1/支撑材料/work/hz/s2_2026-07-13_49QCE.tif')[..., 0]
mndwi = np.where(mndwi > 0, (mndwi.astype(np.float32) - 101.0) / 100.0, np.nan)    # 指数×100+101

with open('hengzhou1/支撑材料/work/hz/roadgraph.pkl', 'rb') as f:
    road = pickle.load(f)
```

**注意**：`att1_*.np{n}z` 的第 i 个切片对应 `dataset_v2/tiles/` 里按名字排序的第 i 个瓦片
（`0001` → 0）。改动瓦片集合后必须重新核对索引。

---

## 5 复现数据获取（需要联网时）

原始来源：Copernicus DEM GLO-30、JRC Global Surface Water、ESA WorldCover 2021、
Sentinel-1/2 RTC（Microsoft Planetary Computer）、Landsat C2 L2（USGS）、OSM。
本仓库不含下载脚本（主包缺失）。若需重建，按上表的"内容与编码"逐项下载后重采样到对应网格即可。
