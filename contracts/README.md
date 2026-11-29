# Q1–Q5 结果接口

`result_bundle.json` 是论文的唯一结果源。每个问题只写自己的对象，不覆盖别人的字段。
论文中的数字、图表和结论都从这里取。当前 bundle 已同步到论文草稿、Q3 迁移结果和
Q4/Q5 多情景规范。

## 文件

- `result_bundle.schema.json`：字段定义。
- `result_bundle.json`：当前唯一结果包，已填入最新已知结果。
- `validate_bundle.py`：无第三方依赖的校验器，并生成 Markdown/LaTeX 表。

## 状态

- `complete`：结果和必要证据齐全，可以在论文中作为主结果。
- `partial`：有结果，但缺数据、缺验证或只覆盖部分区域；论文必须写明限制。
- `blocked`：当前不能计算；`metrics` 可以为空，但 `limitations` 必须说明原因。
- `not_started`：尚未开始。

## 通用字段

每个 `q1`–`q5` 对象都有：

```json
{
  "status": "partial",
  "claim_status": "provisional_dry_run",
  "headline": "一句话结论",
  "cohort": "样本、时间、区域、阈值口径",
  "model_id": "可选，模型或变体 ID",
  "metrics": {},
  "artifacts": [
    {"path": "results/.../figure.png", "role": "figure"}
  ],
  "limitations": ["没有目标区真值"],
  "paper_claims": ["论文中允许出现的结论"]
}
```

规则：

- 面积单位统一 `km2`，比例统一 0–1，时间统一分钟。
- 缺失值用 `null`，不要用 0 代替。
- `claim_status` 必须是 `paper_grade`、`provisional_dry_run`、`diagnostic_only` 或 `blocked`。
- `paper_grade` 才能进正文结果；`provisional_dry_run` 只能进方法演示和限制。
- `artifacts[].role` 使用 `figure`、`table`、`raster`、`model`、`report`。
- `paper_claims` 只写有证据的结论；否定性结论也写进来，例如“不能宣称显著优于树模型”。

## 各问建议指标

### Q1

`iou`、`f1`、`precision`、`recall`、`area_error_km2`、`relative_area_error`、
`quantity_error_km2`、`allocation_error_km2`、`allocation_share`、`landcover_fp`、
`landcover_fn`。

### Q2

`fusion_iou`、`fusion_f1`、`fusion_area_error_pct`、`optical_only_iou`、`sar_only_iou`、
`iou_mean`、`iou_sd`、`f1_mean`、`f1_sd`、`paired_p_vs_gbdt45`、
`severity_balanced_recall`、`grade_change_prob_5pct`。

### Q3

`model_transfer_area_km2`、`optical_threshold_area_km2`、`overlap_km2`、
`model_share_in_threshold_pct`、`threshold_covered_pct`、`per_model_spread_km2`、
`threshold`、`ground_truth`。没有真值时 `ground_truth` 必须是 `null`，并在
`limitations` 写明。

当前 Q3 必须同时保留两个数：光学候选约 `57.4 km2`，24 通道迁移变体约 `3.22 km2`。
迁移变体不是 22 通道主线，不能合并成“模型精度”。

### Q4

`n_units`、`n_scored`、`scenario_count`、`class_counts`、`median_grade_retention`、
`full_agreement_fraction`、`population_support`、`sensitivity`、`missing_layers`。

当前 `claim_status` 为 `provisional_dry_run`：七情景集合分级可写方法，不能写横州灾情排名。

### Q5

`task`、`objective`、`scenario_count`、`supply_assumption`、`mean_coverage`、
`worst_scenario_coverage`、`equal_share_mean_coverage`、`best_single_scenario_mean_coverage`、
`supply_fraction`、`depot_node`、`delta_vs_best_baseline`、`scenario_only`。

当前 `claim_status` 为 `provisional_dry_run`：可写随机规划和稳健性，不能写真实调度命令。

## 使用

```bash
python contracts/validate_bundle.py contracts/result_bundle.json
python contracts/validate_bundle.py contracts/result_bundle.json --check-paths
python contracts/validate_bundle.py contracts/result_bundle.json --emit-md problem1/paper/generated/summary.md
python contracts/validate_bundle.py contracts/result_bundle.json --emit-tex problem1/paper/generated
```

`--emit-tex` 会生成 `contract_summary.tex` 和 `q1_metrics.tex` … `q5_metrics.tex`，
可以直接在官方 LaTeX 模板里 `\input{}`。生成文件只是视图，不要手改；改 bundle 后重新生成。
