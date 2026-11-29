# 论文交付契约

这份文件约束两件事：论文写什么，以及各问题用什么接口交付结果。原则是
**论文只引用一个结果包，不从聊天记录、旧 README 或临时截图里抄数字**。

## 1. 固定论文结构

唯一论文主文件是 `problem1/paper/main.tex`，编译说明见
`problem1/paper/README_COMPILE.md`。必须用 XeLaTeX 编译两次；不要另建第二份论文。

章节顺序以现有 `main.tex` 为准：

| 章节 | 必须回答 | 主要证据 |
|---|---|---|
| Abstract | 五问各做了什么、最关键的 3–5 个数字、主要局限 | `contracts/result_bundle.json` |
| Introduction | 题目要求、研究区、时间窗、贡献边界 | 官方题目 |
| Problem and Data | 数据来源、时间、覆盖、处理、缺失与假设 | `DATA_EXTERNAL.md`、`data_policy` |
| Preprocessing and Quality Control | 网格、有效域、辐射归一化、真实像元面积 | 各问 `cohort`、`artifacts` |
| Dataset Partition and Audit | 空间分块、泄漏检查、标签语义 | `q1`、`q2` |
| Problem 1 | 识别模型、独立样本评价、面积误差、地类误检漏检 | `q1` |
| Problem 2 | 多源融合、强度分级、误差传播 | `q2` |
| Problem 3 | 横州应用、光学候选与迁移模型的分歧 | `q3` |
| Problem 4 | 评估单元、指标体系、权重、排序与稳健性 | `q4` |
| Problem 5 | 选定任务、目标、需求、资源、约束、方案 | `q5` |
| Conclusions | 只总结已验证的结论 | `paper_grade` 指标 |
| Limitations | 没有真值、缺测、域偏移、不可外推的部分 | 各问 `limitations` |
| Reproducibility | 命令、数据、版本、校验和 | `artifacts`、论文附录 |

建议信可以放在附录或单独文件，但必须复用正文的 Q4/Q5 结论，不能另起一套数字。

### 1.1 声明级别

每个问题必须在 bundle 中填写 `claim_status`：

| `claim_status` | 能否进论文 |
|---|---|
| `paper_grade` | 可以进正文结果，但必须写 cohort |
| `provisional_dry_run` | 只能进方法演示和限制，不能进结论 |
| `diagnostic_only` | 只能说明失败模式或敏感性，不作为主结果 |
| `blocked` | 不能写成结果，只能写缺什么 |

当前 Q3 的迁移变体是 `paper_grade`，但必须注明它是独立的 24 通道 dropout 变体，
不是 22 通道主线。当前 Q4/Q5 是 `provisional_dry_run`，不能写成横州真实灾情或调度结果。

## 2. 数字纪律

论文中出现的每个结果数字，必须属于以下三类之一：

1. `contracts/result_bundle.json` 中的 `metrics`；
2. 明确标注的文献值，并给出处；
3. 明确标注的假设值，并说明取值理由和敏感性。

现有 `main.tex` 是已写草稿；其中尚未进入 bundle 的数字，定稿前必须补录或删除，
不能以“论文里已经有”为理由跳过校验。

禁止：

- 把源域五折 OOF 分数写成横州目标域精度；
- 把光学 MNDWI 估计写成 Q2 模型输出；
- 把没有真值的 Q3 结果写成“验证精度”；
- 把 Q4 的候选排序写成真实灾情认证；
- 把 Q5 的情景优化写成真实调度命令；
- 混用不同样本、不同阈值、不同有效域的指标。

每个指标必须带 cohort，例如：

- `Attachment 1, five-fold OOF, 168 test tiles/fold, threshold 0.5`
- `Hengzhou 2026-07-13 optical, no pixel-level ground truth`

## 3. 图表纪律

- 图名前缀：`fig_q1_`、`fig_q2_`、……；表名前缀：`tab_q1_`、`tab_q2_`、……。
- 每张图/表在 bundle 的 `artifacts` 中有路径和角色。
- 正文只引用 bundle 中存在的图表；不要引用临时生成的 `tmp/` 图片。
- Q3–Q5 的图必须注明“候选/情景/未验证”，不能只写“洪涝范围”或“灾情等级”。

## 4. 写作顺序

1. 冻结 Q3 叙事：光学候选 `57.4 km2` 与迁移变体 `3.22 km2` 是两个独立证据，不能合并。
2. Q4/Q5 只按 `provisional_dry_run` 写方法、稳健性和限制，不写成横州结论。
3. 运行 `contracts/validate_bundle.py`，先生成摘要表和各问指标表。
4. 按 `main.tex` 现有章节写“方法—结果—局限”，不新增实验。
5. 最后写摘要和建议信，只从 bundle 取数。

## 5. 提交前检查

- [ ] `contracts/result_bundle.json` 通过校验。
- [ ] Q1–Q5 的 `status` 与论文措辞一致：`complete`、`partial`、`blocked` 不能混写。
- [ ] Q3 的验证口径写明“无目标区像素级真值”。
- [ ] Q3 明确区分光学候选与 24 通道迁移变体，没有把迁移变体写成主线成功。
- [ ] Q4 的缺测项为 `null`，没有填 0 或拍脑袋补值。
- [ ] Q4/Q5 的 `claim_status` 是 `provisional_dry_run` 时，没有写进结论。
- [ ] Q5 的仓库、车辆、供给量、封路规则都标为假设或实测。
- [ ] 论文中每个数字都能在 bundle 或文献中找到。
- [ ] 图表路径存在，编号与正文一致。
