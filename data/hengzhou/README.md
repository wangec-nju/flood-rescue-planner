# 横州洪水研究数据

以下路径相对于本目录。原支撑材料、补充观测和参考模型输出各有对应目录。

| 路径 | 内容 |
|---|---|
| `grid.json` | 横州 10 米分析网格 |
| [observations/sentinel1](observations/sentinel1) | 8 期 Sentinel-1 RTC VV/VH |
| [observations/sentinel2/support_package](observations/sentinel2/support_package) | 原支撑材料的指数图、灾前合成日序 |
| [observations/sentinel2/scl](observations/sentinel2/scl) | 补充检索的 40 张 20 米场景分类裁片 |
| [observations/sentinel2/reflectance_20m](observations/sentinel2/reflectance_20m) | 30 景的 B03、B08、B11，共 90 张。B03、B08 使用发布方的 20 米概览层，B11 为原生 20 米 |
| [observations/sentinel2/water_indices_20m](observations/sentinel2/water_indices_20m) | 7 月 3 日、7 月 10 日、8 月 9 日、8 月 12 日的晴空 NDWI / MNDWI，浮点值，NoData 为 −9999 |
| [observations/landsat](observations/landsat) | 8 张 Landsat 8/9 指数与 QA 图 |
| [reference/static](reference/static) | 历史水体出现频率、土地覆盖，以及由 Release 补充的高程、坡度、HAND |
| [exposure/population](exposure/population) | WorldPop 2026 年约 100 米人口栅格，单位为估计人数／像元 |
| [exposure/medical](exposure/medical) | 医疗设施名录，原地图坐标系和核验状态见 CSV |
| [infrastructure/roads](infrastructure/roads) | OSM 路网及栅格采样点 |
| [predictions](predictions) | 支撑材料的 DTF-Net 五期预测，共 25 张 |
| [benchmarks/gfm/scenes](benchmarks/gfm/scenes) | Copernicus GFM 的 21 景文件及参考水体掩膜，共 85 张 |
| [benchmarks/gfm/daily](benchmarks/gfm/daily) | 7 月 4、16、28 日的 20 米洪水图，0 为无洪水、1 为洪水、255 为无数据 |
| [catalogs/2026-06_to_08](catalogs/2026-06_to_08) | 新数据的场景目录、检索与覆盖结果，含找不到合格影像的时间窗 |

## 网格与范围

```json
{"crs": "EPSG:32649", "x0": 272290.0, "y0": 2486780.0,
 "x1": 359050.0, "y1": 2560770.0, "W": 8676, "H": 7399}
```

10 m 分辨率，86.76 × 73.99 km ≈ **6420 km²**。原支撑材料的遥感栅格以此为准。补充光学指数与 GFM 日图为 20 米，各景裁片与人口栅格保留各自的地理参考。

---

## 原支撑材料的格式

| 类别 | 数量 | 文件 | 内容与编码 | 体积 |
|---|---|---|---|---|
| Sentinel-1 | 16 | `s1_<日期>_vv.tif`、`_vh.tif` | RTC γ⁰ 后向散射，**uint8，`(dB+35)×5`，0 = 无数据** | 712 MB |
| S2 成像日序 | 1 | `s2_pre_doy.tif` | 每像元的成像日序，uint16，0 = 无覆盖 | 0.5 MB |
| S2 灾中/灾后 | 14 | `s2_<日期>_<图幅>.tif` | 3 波段 **MNDWI, NDWI, SCL**，uint8，**`指数×100+101`**，0 = 无覆盖 | 322 MB |
| Landsat 8/9 | 8 | `ls_<日期>_<行列号>.tif` | 3 波段 **MNDWI, NDWI, QA**；QA：1 陆地 / 2 水体 / 3 云 / 0 无覆盖 | 82 MB |
| 静态图层 | 2 | `static_occ.tif`、`static_wc.tif` | JRC 水体出现频率 (%)、WorldCover 2021 类别，float32 | 19 MB |
| 路网 | 1 | `roadgraph.pkl` | OSM 路网 + 各路段用于取值的栅格采样点 | 5.5 MB |
| 网格 | 1 | `grid.json` | 见上 | — |

**日期**

- S1 八期：`2026-05-22` `06-03` `06-15` `06-27` `07-04` | 洪水 07-06 | `07-16` `07-28` `08-09`
- S2 三期：`07-12`（2 幅）`07-13`（6 幅）`07-25`（6 幅）
- Landsat 四天：`07-09` `07-10` `07-17` `07-18`
- 图幅：`48QZK` `48QZL` `49QBE` `49QBF` `49QCE` `49QCF`

---

## 缺失的 4 个文件（超过 100 MB，走 Release）

| 文件 | 体积 | 内容 |
|---|---|---|
| `s2_pre_mosaic.tif` | 866 MB | S2 灾前晴空合成，**6 波段 B02/B03/B04/B08/B11/B12**，uint16，`反射率×10000`，2026-04-01～07-03 |
| `static_slope.tif` | 195 MB | 坡度 (°)，float32 |
| `static_hand.tif` | 192 MB | HAND 相对河网高度 (m)，float32 |
| `static_dem.tif` | 157 MB | 高程 (m)，float32 |

**获取方式**：GitHub Release 标签 `hengzhou-v1` 的附件：

```
https://github.com/wangec-nju/flood-rescue-planner/releases/tag/hengzhou-v1
```

下载后把 `s2_pre_mosaic.tif` 放到 `observations/sentinel2/support_package/`，另三个文件放到 `reference/static/`，文件名保持不变。

---

## 读取示例

```python
import json, pickle
import numpy as np
import tifffile as tf

D = 'data/hengzhou/'

# Sentinel-1：存储值 -> dB
a = tf.imread(D + 'observations/sentinel1/s1_2026-07-16_vv.tif')
vv_db = np.where(a > 0, a / 5.0 - 35.0, np.nan)

# S2 灾中/灾后：3 波段，指数 = (存储值 - 101)/100
s2 = tf.imread(D + 'observations/sentinel2/support_package/s2_2026-07-13_49QCE.tif')
mndwi = np.where(s2[..., 0] > 0, (s2[..., 0].astype(np.float32) - 101.0) / 100.0, np.nan)
scl = s2[..., 2]                      # 场景分类

# 静态层（Release 下载后）
dem = tf.imread(D + 'reference/static/static_dem.tif')
hand = tf.imread(D + 'reference/static/static_hand.tif')

# 路网
with open(D + 'infrastructure/roads/roadgraph.pkl', 'rb') as f:
    road = pickle.load(f)

g = json.load(open(D + 'grid.json'))
```

---

## 用之前必须知道的四件事

**1. Landsat 基本不可用**：两个主幅（`125044`）云量 **95.4% / 92.8%**，其余幅 81–98% 无覆盖；
且所有 Landsat 幅里水体（QA=2）占比只有 0.0–0.1%。不要把它作为水体识别的主力。

**2. S2 灾中/灾后每幅只覆盖局部**，必须镶嵌后再用：

| 日期 | 各幅有效覆盖 |
|---|---|
| 07-12 | 只有 2 幅：12.2%、64.9% |
| 07-13 | 6 幅：3.0 / 24.7 / 7.7 / 41.2 / 12.2 / 64.9% |
| 07-25 | 同 07-13 |

**3. 横州是森林 + 丘陵，正好是问题一模型最差的两类**：

| 静态层 | 实测 |
|---|---|
| WorldCover | 中位 = **10（树）**，p95 = 50（建成区） |
| 高程 | 中位 **102 m**，最大 1129 m |
| 坡度 | 中位 **9.6°**，p95 26.6° |
| 常年水体频率 | 中位 0，p95 仅 0.6% |

问题一的按类召回：农田 0.909、湿地 0.933，但**树 0.528、建成区 0.462**。
附件 1 的训练区以农田/湿地为主。**所以不要把问题一的 0.751 IoU 直接外推到横州。**

**4. S1 全域统计里洪水信号很弱**：灾前（07-04）→灾中（07-16），整体中位只变 **−0.20 dB**，
"很暗"像元占比 2.82% → 3.26%（≈ 新增 28 km²）；而 07-28、08-09 洪水应已退去，暗像元反而更多
（3.68% / 3.53%）。可能原因：洪水只发生在河谷条带（被 6420 km² 的全域统计稀释）、
或者 7 月正值水稻泡田期造成混淆。

**所以不要用全域阈值下结论**，必须看空间分布；建议先用 S2 的 MNDWI（07-13）定位水体，
再用 S1 的变化交叉验证。

---

## 数据来源

Copernicus DEM GLO-30、JRC Global Surface Water（1984–2021）、ESA WorldCover 2021、
Sentinel-1/2 RTC（Microsoft Planetary Computer）、Landsat 8/9 C2 L2（USGS）、
OpenStreetMap。版权归各原始提供方，此处仅供复现本文结果。
