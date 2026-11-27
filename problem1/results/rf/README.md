# Problem 1 · step 3: random forest

Script: [`rf_model.py`](../../rf_model.py). Outputs: `results.json`, `model.pkl`, two figures.

## Why a hand-written forest

`scikit-learn` is not installed in this environment, so the forest is implemented here:
histogram-based CART (pre-binned features, class-weighted Gini), 40 trees, depth 12,
`min_samples_leaf=25`, 60% feature subset per split, seed 0. Training takes ~4 min on
24 CPU cores and is deterministic.

## Protocol (unchanged from the earlier steps)

- inputs: optical bands + SAR value + multi-scale SAR neighbourhood statistics (16 features),
  **no label-derived and no test-derived input**;
- fit on train (193 800 sampled pixels, positive rate 22.7%);
- probability threshold chosen on **val** by pooled pixel F1;
- test used once, scored through `metrics.py`;
- 15 empty-label tiles stay in the false-positive statistics; results reported with and
  without the 9 repaired tiles.

## Result

Threshold selected on val: **p = 0.80** (val F1 0.866, P 0.911, R 0.825).

| test metric | value |
|---|---|
| Precision | **0.958** |
| Recall | 0.706 |
| F1 | **0.813** |
| IoU | **0.685** |
| 真值 / 预测面积 | 70.06 / 51.63 km² |
| 池化相对面积误差 | **−26.3%**（|ΔA| = 19.26 km²） |
| 逐瓦片 \|相对误差\| 中位数 | 0.548 |
| 空瓦片误报面积 | **0.036 km²** |

## 三步递进（同一划分、同一评估契约、同一阈值选择准则）

| | 仅阈值 | 减灾前水体 | 随机森林 |
|---|---|---|---|
| Precision | 0.503 | 0.903 | **0.958** |
| Recall | 0.648 | 0.626 | **0.706** |
| F1 | 0.567 | 0.739 | **0.813** |
| IoU | 0.395 | 0.587 | **0.685** |
| 池化面积误差 | **+28.8%** | −30.7% | −26.3% |
| 空瓦片误报 km² | 5.04 | 0.041 | 0.036 |

IoU 单调上升（0.395 → 0.587 → 0.685），但**池化面积误差在第二步变号后基本停在 −26%**，
因为误差性质已经从"误检主导"变成"漏检主导"：面积召回只有 70.6%。

## 特征重要性（Gini 重要性占比）

| 特征 | 占比 |
|---|---|
| SAR 7×7 均值 | **0.323** |
| SAR 7×7 标准差 | **0.135** |
| 相对水体指数 (B2−B4)/(B2+B4) | 0.081 |
| B2 5×5 均值 | 0.078 |
| SAR 3×3 均值 | 0.076 |
| B4 5×5 均值 | 0.064 |
| B3 / SAR / B4 原值 | 0.060 / 0.054 / 0.027 |
| 其余（B1/B2/指数/局部标准差） | < 0.02 each |

**SAR 及其实地邻域统计合计约 0.61**，光学约 0.31。解读：单像元 SAR 受斑点影响不可靠，
森林主要靠"这一片区域的散射水平与起伏"来判断；光电信息是补充。

这个分布同时解释了残余误差：在 SAR 对比度本身就弱的地方（被淹没的植被、城区积水），
森林可依赖的判决依据很少，光学贡献不足以补上 → 漏检（FN 27.4 万像元）。

## 需要披露的问题

1. **阈值在面积意义上不可迁移**：同一 p=0.80，val 上池化面积误差 −9.4%，test 上 −26.3%。
   像素指标迁移良好（F1 0.866 → 0.813），面积指标迁移很差。这与前面 P1/P11 的结论一致：
   **面积误差是最脆弱的指标，不能单独作为选型或调参依据**。
2. `sensitivity.flagged = True`：test 中带真值的修复瓦片只有 1 个，属小样本效应；
   按约定需在论文中单独讨论修复假设，不能只报 `all`。
3. 森林的召回上限受手工特征限制。下一步（U-Net）应针对"被淹没植被/城区"的漏检，
   而**判别依据要从"邻域统计"转向"形状与空间连续性"**——这正是卷积网络能提供的增量。

## Reproduce

```powershell
python problem1\rf_model.py     # 约 4 分钟，结果写入 results/rf/
```

## Self-check

- 首版把第二步的对比**重算**了一遍，还错误地重排了水体分类器的特征顺序；已改为直接读取
  `results/water_classifier/results.json`，避免两处逻辑不一致。
- 首版输出里 `sum_abs_error_km2` 存的是**带符号**误差求和（RF 为 −18.44 km²），名不符实。
  已在 `metrics.py` 拆成 `sum_signed_error_km2` 与 `sum_absolute_error_km2`，三个结果集已全部重跑。
