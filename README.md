# 交接说明书 · Flood Rescue Planner（2026 APMCM A 题）

本文件写给**下一位接手的 AI 助手**。它假设你没有本次对话的任何上下文。
读完之后你应该能：判断现在做到哪、按顺序重跑已有结果、知道下一步做什么、以及不踩已经踩过的坑。

---

## 0. 30 秒定位

- **赛题**：2026 APMCM Problem A，五问链条 = 影像识别 → 多源融合/分级 → 横州真实案例 → 区域灾情评估 → 救援优化 + 建议书。
- **当前进度**：**问题一已完成**（四个模型 + 五折折外评估 + 保序校准 + 选型）。
  主结论：选定 U-Net base48，**五折折外 IoU 0.751 ± 0.088**、面积偏差 **+0.5% ± 13.0%**；
  集成无显著增益（p=0.37），此前单次划分上的 IoU 0.765 **已撤下**（不可复现）。问题二至五未开工。
- **外部数据已就位**：横州 S1/S2/Landsat/静态层/路网、附件切片的 DEM/HAND/JRC/WorldCover **都在本地**，
  问题三可离线完成。清单、编码与**核验结果（其中 S1 时间不匹配的警告）**见 [`DATA_EXTERNAL.md`](DATA_EXTERNAL.md)。
- **能直接跑吗**：能。仓库里带了 1000 个已处理瓦片（`problem1/dataset_v2/tiles/`，374 MB），无需外部数据即可复现问题一全部结果。
- **最大风险**：如果用"灾后水体"当标签、或随机划分训练/测试，会得到看起来很好但完全错误的结论。见 §3、§7。

---

## 1. 环境

| 项 | 值 |
|---|---|
| Python | 3.14.2（`C:\Users\Ouzihsul\AppData\Local\Programs\Python\Python314\python.exe`） |
| 已装 | numpy 2.3.5、scipy 1.17.1、**torch 2.12.0+cpu**、tifffile、matplotlib |
| **不可用** | **scikit-learn、lightgbm**（所以随机森林/GBDT 是自写实现；不要写 `import sklearn`） |
| 硬件 | 24 核 CPU，无 GPU（U-Net 用 CPU 训练，单次 30–60 分钟） |

```bash
python -m pip install -r requirements.txt
```

---

## 2. 目录地图

```
flood-rescue-planner/
├── README.md                     ← 本文件
├── DATA_EXTERNAL.md              ★外部数据清单与核验（横州/附件图层/S1 的坑）
├── TEAM_BRIEF.md                 组内选型说明（四个模型是什么、怎么选、怎么分工）
├── requirements.txt
├── scripts/
│   ├── run_all.ps1               一键复现全部已完成结果
│   └── export_tiles.ps1          把 tiles 打成 zip（走 Release / 网盘）
└── problem1/
    ├── PAPER_NOTES.md            ★论文要点 P1–P18，每条带证据数字，写论文时按编号取用
    ├── README_v2.md              数据集构造与验收的详细说明（20 项校验逐条）
    ├── metrics.py                ★评估契约，三条锁定规则在此强制执行
    ├── dataset.py                瓦片加载器 / ENL 滤波 / 面积工具
    ├── pipeline_v2.py            数据管线：统一网格、坏批次修复、空间划分
    ├── radiometry.py             ENL 实测、双锚点归一化、8 通道组装
    ├── cv5.py                    五折空间划分（分量制）
    ├── baseline_threshold.py     阶段1：纯 SAR 阈值（已完成）
    ├── water_classifier.py       阶段2：灾前水体分类器（已完成）
    ├── rf_model.py               阶段3：自写直方图随机森林（已完成）
    ├── gbdt_model.py             阶段4：自写直方图牛顿提升（已完成）
    ├── unet_model.py             阶段5：8 通道 U-Net，BCE+Dice（已完成）
    ├── ensemble_calibration.py   阶段6：保序校准 + 权重搜索（已完成）
    ├── blend_probe.py            强制混合的对照实验（证明集成无增益）
    ├── validate_dataset_v2.py    20 项独立校验（应全绿）
    ├── acceptance_review_v2.py   第三方审计，不导入本项目模块
    ├── dataset_v2/
    │   ├── tiles/*.npz           1000 个瓦片（opt/sar/label/valid/meta）
    │   ├── index.csv             每瓦片元数据：footprint、面积、有效比例、标记、split
    │   ├── splits.json           固定三划分（final holdout，别动）
    │   ├── folds5.json           五折方案 + 粒度取舍扫描
    │   ├── qc_report.json
    │   └── qc/                   QC 图、校验结果、标签语义、划分摘要
    ├── results/
    │   ├── baseline_threshold/   协议、阈值扫描、分层归因、误差图、results.json
    │   ├── water_classifier/     系数/效应量/掩膜图、组合效果
    │   ├── rf/                   特征重要性、掩膜、model.pkl
    │   ├── gbdt/                 牛顿提升：重要性、掩膜、model.pkl
    │   ├── unet/ base32 版       训练曲线、掩膜、results.json（模型权重不入库）
    │   ├── unet_b48/ 选定版      同上；单划分 IoU 0.739、软面积 +0.2%
    │   ├── cv5/                 ★五折折外：折内训练 + 嵌套校准/集成评估（P21）
    │   ├── gbdt_lgbm/           LightGBM 对照，验证自写实现（P20）
    │   ├── unet_lr2e3/ 失败对照  lr=2e-3 早停在第 20 轮，IoU 仅 0.653
    │   ├── ensemble/             ★校准、集成、选型的完整论证
    │   └── preprocess_v3/        ENL 实测、归一化诊断、对比度普查
    ├── alignment_check/          旧版对齐试验（历史产物，勿用）
    ├── preprocess_checklist.py   旧版预处理（已被 pipeline_v2 取代，留作对照）
    └── paper/main.tex            LaTeX 初稿（只有数据章节；PDF 可能过期）
```

---

## 3. 三条不可违反的规则

这三条是**实测结论**，不是偏好。违反其中任何一条，结果都会看起来合理但是错的。

### 规则 1：标签是「新增淹没」，不是「灾后全部水体」

实测（全 1000 瓦片）：P(灾前是水｜标注)=**0.51%**、P(标注｜灾前是水)=**1.48%**。
标注区在灾前近红外上比一般陆地**更亮**（150 vs 108），说明这些像元灾前是植被/农田。

因此：监督目标 = `灾后水体 ∩ ¬灾前水体`。直接拿 SAR 阈值当"淹没"会系统性高估面积约 **+34%**。

### 规则 2：面积用逐瓦片真实像元面积，不能用 100 m²/像元

脚本用椭球曲率半径 M(φ)、N(φ) 逐瓦片算：**74.79–75.40 m²/像元**（均值 75.02）。
按 100 m² 算会高估 33%。面积一律用 `meta['pixel_area_m2']`。

### 规则 3：评估走 `metrics.py`，三件事它已经帮你守住

1. **15 个空标签瓦片**保留为负样本、照常计误报；真值面积为 0 时**不算该瓦片相对面积误差**（返回 `None`）。
2. **滤波默认关闭**；`lee_filter_enl()` **没有默认 ENL**，不实测就抛错。
3. **9 个修复瓦片**保留（`label_repaired=1`）；结果固定输出
   `all` / `exclude_repaired` / `repaired_only` / `repaired_with_truth`，差值超阈值即 `flagged=True`，必须在报告里单独讨论。

面积必须同时报：**池化带符号误差**、**逐瓦片绝对相对误差中位数**、**软面积（Σ p·a）**。
**不要**用逐瓦片相对误差的算术平均——真值只有几十个像元的瓦片会把均值抬到几千个百分点。

---

## 4. 复现全部已完成结果

按顺序执行（约 25 分钟；U-Net 需要 GPU，纯 CPU 也能跑但要 40–60 分钟）：

```bash
python problem1/validate_dataset_v2.py      # 期望 20/20 通过
python problem1/acceptance_review_v2.py     # 期望 9 类失败全为 0
python problem1/radiometry.py               # ENL 实测 + 归一化诊断 → results/preprocess_v3/
python problem1/baseline_threshold.py       # 阶段1 → results/baseline_threshold/
python problem1/water_classifier.py         # 阶段2 → results/water_classifier/
python problem1/rf_model.py                 # 阶段3，约 4 分钟 → results/rf/
python problem1/gbdt_model.py --rounds 150 --depth 8    # 阶段4，约 5 分钟 → results/gbdt/
python problem1/unet_model.py --epochs 60 --batch 12 --base 48 \
        --out results/unet_b48              # 阶段5，GPU 约 12 分钟 → results/unet_b48/
python problem1/ensemble_calibration.py     # 阶段6，约 4 分钟 → results/ensemble/
python problem1/blend_probe.py              # 集成对照，约 4 分钟
python problem1/cv5.py                      # 五折 → dataset_v2/folds5.json
```

预期关键数字（对上说明环境正常）：

| 命令 | 应看到 |
|---|---|
| `validate_dataset_v2.py` | `20/20 checks passed` |
| `acceptance_review_v2.py` | `failures` 全部为 0；`max_sar_interpolation_error ≈ 7.6e-06` |
| `radiometry.py` | `enl_median ≈ 83.4`；`p10_spread_after ≈ 1.5e-06` |
| `baseline_threshold.py` | test IoU **0.395**、池化面积误差 **+0.288** |
| `water_classifier.py` | test Precision **0.903**、IoU **0.587**、面积误差 **−0.307** |
| `rf_model.py` | test IoU **0.685**、F1 **0.813**、面积误差 **−0.263** |
| `gbdt_model.py` | test IoU **0.744**、F1 **0.853**、面积误差 **−0.181** |
| `unet_model.py` | test IoU **0.739**、F1 **0.850**、软面积 **+0.002** |
| `cv5_run.py` + `cv5_calibrate.py` | 五折折外 U-Net **0.751 ± 0.088**、集成(面积) **0.770 ± 0.074**（p=0.37 不显著） |
| `ensemble_calibration.py` | 权重退化为单一模型；U-Net 软面积 **+0.2%**、GBDT **−13.5%** |
| `cv5.py` | 5 折各 161–168 瓦片、跨折共享边 **0** |

**注意**：`rf_model.py`、`gbdt_model.py`、`ensemble_calibration.py` 都会读取前一步的
`results/*/results.json` 或 `model.pkl` 做对比，**顺序不能颠倒**。
`unet_model.py` 的 `model.pt`（约 30–67 MB）未入库，需要自己跑一次生成。

---

## 5. 我已经做完什么

### 5.1 数据管线（`pipeline_v2.py` → `dataset_v2/`）

发现并修掉的问题（都可复现）：

| 问题 | 证据 | 处理 |
|---|---|---|
| 三套栅格不在同一网格 | 光学→标签 x 偏移 0–0.47 px；SAR→标签 0.257 px | 以灾前光学网格为基准统一；光学 bit-exact、标签最近邻、SAR 掩膜双线性 |
| 9 个瓦片是异常批次 | SAR 左右各 6/7 列全 0 填充（3 328 px，占零值 99.1%）；标签 x 像元尺寸 −5.06% | 填充列设 NoData；标签按"实际画在 SAR 有效区第 6–248 列"锚回，IoU 0.110→0.276 |
| 零值语义未区分 | 边框整列 0 vs 零散 0（65 瓦片 258 px 真暗水） | 前者 NoData，后者保留 |
| 旧 Lee 滤波用整景方差当噪声方差 | k 随场景漂移 0.13–0.30 | 从数据集移除；ENL 实测后再决定 |
| 划分泄漏 | 索引相邻≠空间相邻（中心在相差半瓦片的子网格上）；第一版实测 41 条跨划分共享边 | 改按真实 footprint 建连通分量 + 缓冲；复测 **0 共享边**、最小间距 2088 m |

产物：1000 个 npz（`opt` uint8 逐位相同 / `sar` float32 未滤波 NaN⇔无效 / `label` uint8 / `valid` bool / `meta`）。
固定三划分 **train 646 / val 132 / test 130 + 缓冲 92**（`splits.json`，别再改）。

### 5.2 评估契约（`metrics.py`）

支持 `threshold` 参数与**软面积**（Σ p·a）；池化/中位数/软面积三套口径并存。

### 5.3 辐射归一化与 8 通道（`radiometry.py`）

- **双锚点**：每瓦片 p10/p90 → 训练集中位锚点（40.32/125.79）。归一化后 p10/p90 跨瓦片标准差
  29.6/48.5 → **1.5e-06/4.8e-06**；p75 仍留 9.84 残差，证明只去平移与尺度。
- **ENL 实测 83.4**（p25 28.4 / p75 122.8）→ 按此做 Lee，平均改动仅 **2.3/255（近似恒等）**。
- 低对比度瓦片：908 个已分配中 **22 个降级为只平移、4 个恒定**（全局阈值会在这些瓦片上整片误判）。
- 8 通道：`B2, B3, B4, B8, NDVI, NDWI, SAR_norm, SAR_Lee`。

### 5.4 四个模型与最终选型（test 130 瓦片，阈值一律在 val 上选）

| 阶段 | Precision | Recall | F1 | IoU | 面积误差（硬 / 软） | 空瓦片误报 |
|---|---|---|---|---|---|---|
| 1 仅 SAR 阈值（t=36） | 0.503 | 0.648 | 0.567 | 0.395 | +28.8% / — | 5.04 km² |
| 2 减灾前水体 | 0.903 | 0.626 | 0.739 | 0.587 | −30.7% / — | 0.041 km² |
| 3 随机森林 | **0.958** | 0.706 | 0.813 | 0.685 | −26.3% / — | **0.036 km²** |
| 4 GBDT | 0.948 | 0.776 | 0.853 | 0.744 | −18.1% / — | 0.049 km² |
| 5 U-Net base32 | 0.842 | 0.828 | 0.835 | 0.716 | −1.7%（抵消）/ −5.6% | 0.142 km² |
| **6 U-Net base48（选定）** | 0.890 | 0.814 | 0.850 | 0.739 | −8.6% / **+0.2%** | 0.142 km² |

各阶段的完整论证：`problem1/results/{baseline_threshold,water_classifier,rf,gbdt,unet,unet_b48,ensemble}/README.md`。

四条要在论文里说清的东西：

1. **IoU 单调上升，面积误差却先恶化后改善**：误差性质从"误检主导"变为"漏检主导"（RF 面积召回 70.6%）。
   只看池化面积误差会误判"改进无效"。
2. **阈值不能按面积最优选**：val 上面积最优是 t=19，到 test 召回崩到 3.7%、面积误差 −94.8%
   （面积最优是 FP 与 FN 相互抵消的产物）。
3. **U-Net base32 的 −1.7% 是抵消假象**：FP 145 094 ≈ FN 160 445（比值 0.90），
   \|ΔA\| 15.14 km² 并不比 GBDT 的 14.17 好。**校准后的软面积（+0.2%）才是可信估计量**。
4. **集成是负结果**，五折折外**已证实**：按 val 池化 F1 搜权重会退化为单一模型；
   强制 GBDT+U-Net 50/50 曾在单次划分的 test 上得到 IoU 0.765，但五折折外只有 **0.750**
   （与 U-Net 单模型差 −0.0015，**p=0.937**）。**那个 0.765 是噪声，已撤下**。

### 5.5 五折折外评估（主结果，`results/cv5/`）

5 折、816 瓦片、跨折共享边 0；每折的校准表、阈值、集成权重只在训练折上拟合，
留出折从不参与它自己的决策。U-Net 固定 50 epoch（不做早停，否则会用留出折）。

| 方案 | IoU 均值 ± 标准差 | 面积相对误差 | 与 U-Net 配对检验 |
|---|---|---|---|
| RF | 0.710 ± 0.121 | −12.4% ± 17.0% | — |
| GBDT | 0.747 ± 0.104 | −11.1% ± 12.4% | −0.004，p=0.912（打平） |
| **U-Net（选定）** | **0.751 ± 0.088** | **+0.5% ± 13.0%** | — |
| 集成（面积准则） | 0.770 ± 0.074 | −1.3% ± 11.6% | +0.018，**p=0.367（不显著）** |
| 集成（F1 准则） | 0.725 ± 0.089 | −6.7% ± 13.0% | −0.027，p=0.290 |
| GBDT+U-Net 50/50 | 0.750 ± 0.088 | −5.2% ± 8.7% | −0.0015，p=0.937 |

三条要点：

1. **主结果应写成 0.751 ± 0.088**（折间跨度 0.621–0.849），单点 0.739 是假精确；
2. **集成不显著**；面积准则集成的增益集中在第 4 折（U-Net 该折面积偏差 −22%），
   作用是**对冲单模型在个别区域的崩塌**，不是稳定提升；
3. **准则比集成更重要**：按 F1 选权重会逐折退化成单一模型，结果反而更差。

选型只依据 val（F1 0.9071、面积 −4.0%），test 仅作独立复核（与 val 排序一致）。
备份方案 GBDT：5 分钟训练、无需 GPU、精确率 0.950、可解释。

---

## 6. 下一步（按顺序做，每步有验收标准）

### TODO 1：问题一的可选增强（外部数据，先做消融）

`DATA_EXTERNAL.md` 里的静态图层已核验可用：`hand`（相对河网高度）与 `occ`（历史水体频率）
正是区分"新增淹没"与"常年水体"的物理依据，对应当前残余的漏检。

验收标准：在 **val** 上 IoU 或软面积误差有改善才采用；无改善则如实写"外部图层对本数据无增益"。
**不要**把 `att1_s1.npy` 直接当灾后影像——其与标注的时相不匹配（见 `DATA_EXTERNAL.md` §2.2）。

### TODO 2：把五折扩展成论文主口径（已跑通，待写作）

五折折外已完成（`results/cv5/`，见 §5.5）。剩余工作是把论文里的数字统一换成折外均值 ± 标准差，
并在方法章节说明嵌套协议（校准/阈值/权重都不碰留出折）。

可选加强：折外概率上再试 stacking（用逻辑回归做元学习器），但需同样做嵌套，避免又变成自欺。

### TODO 3：问题二（可以立即开始）

融合 + 强度分级（一般/较强/强/极强）+ 面积误差对分级的不确定性传播。
**用校准后的软面积 Σp·a 作为面积估计量**，不要用阈值像元计数（理由见 §5.4 第 3 条）。

### TODO 4：问题三（横州）—— 数据已齐，可离线做

`hengzhou1/` 下有：S1 8 期 × VV/VH、S2 灾前 6 波段（含 SWIR → 可算 MNDWI）、
S2 灾中/灾后（自带 MNDWI/NDWI/SCL）、Landsat 4 期、5 个静态层、OSM 路网图。
跨传感器对齐用 `radiometry.py` 的双锚点归一化。

**必须先决定的一件事**：附件切片是 2020 年洪水，横州是 2026 年，**跨年 + 跨传感器**。
建议的桥梁：用附件切片的 S1（同传感器族）做中间表征，或在横州做无监督阈值 + 时序一致性校验，
把"有监督模型"和"无监督变化检测"并列报告。

### TODO 5：问题四、五

评估单元/暴露度/熵权、救援优化 + 建议书 + 链路闭合检验。
数据：`roadgraph.pkl`（OSM 路网，已带栅格采样点）、WorldCover 土地覆盖。
**仍缺人口数据**（WorldPop 不在扩展包里）。

---

## 7. 已知坑（都是踩过的，别重踩）

1. **别用格网索引判断瓦片相邻**：中心在两套相差半瓦片的子网格上，索引相邻≠空间相邻。
   一律用真实 footprint（`index.csv` 的 `lon_min/lon_max/lat_min/lat_max`）。
2. **别按面积误差选阈值**：会被 FP/FN 抵消欺骗（val 最优 19 → test 召回 3.7%）。
3. **别把 NDWI/NDVI 当物理指数**：四个波段是逐波段独立拉伸的 8 bit 显示值，
   水体在 B1/B2 上反而比陆地亮。NDMI 需要 SWIR，本数据**没有** B11。
4. **别对附件做辐射定标/dB 转换**：没有定标元数据；`10*log10(DN²)−83` 那类公式在这里是错的。
5. **别期待 Lee 滤波有大效果**：按实测 ENL 它近似恒等（2.3/255）。
   早期实现"有效果"是因为噪声方差取错（用整景方差）。
6. **别用 `train_test_split` 做像素级划分**：相邻像元会同时进训练和测试。
7. **别改 `splits.json` 的 test**：它是最终留出集，五折只用于模型比较。
8. **别 `import sklearn`**：环境没有。随机森林用 `rf_model.HistForest`。
9. **别把 `preprocessed_dataset/` 当成当前数据**：那是已废弃的旧产物
   （滤波烧进数据、未对齐、9 个坏批次未处理）。当前数据是 `dataset_v2/`。
10. **别用 `alignment_check/`**：那是单瓦片试验，未应用到批量数据。
11. **`metrics` 里 `aligned/*.npz` 之类历史文件不要当输入**。
12. **报告面积时必须区分"硬面积"（数阈值像元）与"软面积"（Σ p·a）**，两者不能混着比。

---

## 8. 数据策略

| 内容 | 在库 | 说明 |
|---|---|---|
| 代码、结果 JSON、图、文档 | ✅ | 约 10 MB |
| `dataset_v2/tiles/*.npz`（374 MB） | ✅ | 已随仓库提供，克隆后可直接跑 |
| `index.csv` / `splits.json` / `folds5.json` / QC | ✅ | 复核与复现所需的最小元数据 |
| 竞赛原始附件 `paired_dataset/`（376 MB） | ❌ | 团队自备；重建数据集需要它 |
| 旧 `preprocessed_dataset/`（1.3 GB） | ❌ | 已废弃，且已从 git 跟踪中移除（历史里仍有） |

若要重新生成数据集（需要原始附件解压到 `../paired_dataset/`）：

```bash
python problem1/pipeline_v2.py build --force   # 约 3 分钟
python problem1/validate_dataset_v2.py         # 应 20/20
```

要单独分发影像本体：`scripts/export_tiles.ps1` 打成 zip 走 Release / 网盘，
不要塞进 git 历史。

**外部数据同样不入库**（横州 2.38 GB、附件图层 0.89 GB、原始附件 0.37 GB）。
位置、格式、编码与核验结论见 [`DATA_EXTERNAL.md`](DATA_EXTERNAL.md)。

---

## 9. 「你做对了」的自检清单

接手后每完成一项，请对照：

- [ ] `validate_dataset_v2.py` 输出 20/20（改动数据后必须重跑）
- [ ] 任何预测都通过 `metrics.evaluate_predictions`，且同时看到 `all` 与 `exclude_repaired`
- [ ] 阈值/超参只在 val 上选，test 只在最后评一次
- [ ] 面积报了三套口径（池化带符号、逐瓦片中位数、软面积）
- [ ] 空标签瓦片的误报面积被单独列出
- [ ] **报了 FP/FN 比值**：接近 1 说明池化面积误差是抵消来的（P16 的教训）
- [ ] 论文数字能在 `results/*/results.json` 里逐一对上
- [ ] 新增结论已写入 `PAPER_NOTES.md`（编号接续 P19）

---

## 10. 未决问题（需要人类拍板）

1. **NDVI/NDWI 要不要换成"灾前水体概率"**？（实测后者更有用；但会偏离最初 8 通道设定）
2. **问题三的迁移策略**：附件切片是 2020 年洪水、横州是 2026 年，跨年 + 跨传感器。
   是用 S1 做中间表征，还是直接在横州做无监督变化检测 + 时序校验，或两者并列？
3. **论文写作**：`PAPER_NOTES.md` 的 P1–P18 是否按现有编号顺序直接展开成章节？
4. **git 历史**：仓库历史里仍有旧的 1.3 GB 数据集（`.git` 约 896 MB）。
   清掉要重写历史 + force push（不可逆），需人类确认。

---

## 11. 变更记录

**本次（问题一完成）**

- 新增四个模型与校准：`gbdt_model.py`、`unet_model.py`、`ensemble_calibration.py`、`blend_probe.py`。
- 新增结果：`results/{gbdt,unet,unet_b48,unet_lr2e3,ensemble}/`（含失败对照 lr=2e-3）。
- `PAPER_NOTES.md` 增补 **P15–P19**（GBDT 增益、U-Net 抵消假象、校准与集成负结果、
  最终选型、外部数据核验）。
- 新增 `DATA_EXTERNAL.md`（外部数据清单、编码、核验结论与坑）与 `TEAM_BRIEF.md`（组内选型说明）。
- `.gitignore` 补上 `*.pt` 与 LaTeX 中间文件，避免误传 30–67 MB 权重。

**上一版**

- 移除仓库内的旧 `preprocessed_dataset/`（1.3 GB，已废弃）。
- 补齐 `metrics.py`、`radiometry.py`、`cv5.py`、`baseline_threshold.py`、
  `water_classifier.py`、`rf_model.py`。
- 补充 `results/`、`dataset_v2/folds5.json`、`PAPER_NOTES.md`。
- 重写本 README 为面向 AI 接手者的交接说明。
