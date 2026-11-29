# Flood Rescue Planner · APMCM 2026 A 题

## 当前主线

- **唯一主线模型**：22 通道 U-Net，入口为 `problem1/q2_unet22.py`。
- **五折结果**：IoU `0.8166 ± 0.0815`，F1 `0.8972`。
- **训练说明与复现步骤**：`problem1/results/q2_unet22/README.md`。
- **仓库规则**：`AGENTS.md`。当前结果、图表和论文表述只能使用主线模型。

相对此前的 8 通道 U-Net，22 通道版本五折提升 `+0.0652`（`p=0.079`）；相对 45 维 LightGBM
提升 `+0.0126`（`p=0.411`）。后者在五折上不能称为显著优势。

## 当前工作

- **Q1 土地覆盖误差**：`docs/土地覆盖误检漏检与面积估计-Q1.md`。
- **Q3 迁移实测**：`problem3/results/p3_transfer/results.json`。24 通道 dropout 变体报 `3.22 km²`，与光学候选 `57.4 km²` 只重叠 `0.49 km²`；这是实测限制，不是主线成功。
- **Q4/Q5 多情景重构**：`docs/Q4-Q5-重构版-多情景.md`。七个候选情景互相矛盾（O13 与 C2 排序 Spearman 0.547），改为集合分级与样本平均随机分配；P3 迁移只有聚合面积、概率栅格未入库，输出仍标注 `provisional_dry_run`。
- **数据资产盘点**：`docs/数据资产清单.md`，按类型与用途列出全仓文件、体积与重复。
- **横州数据与 Q2–Q4**：`docs/横州Q2-Q4实测与复现.md`、`docs/横州数据接入与运行.md`。
- **Q3 光学候选与迁移对照**：`problem3/README.md`、`problem3/REPORT.md`。
- **数据来源与限制**：`DATA_EXTERNAL.md`、`problem1/results/q2_unet22/README.md`。

Q3 目前没有横州像素级真值。云量、SAR 失效和目标域标签缺失都限制了可直接报告的精度，
不能把 Q1/Q2 的源域分数当作 Q3 精度。

## 论文交付

- 固定章节、数字纪律和图表命名：`PAPER_CONTRACT.md`。
- Q1–Q5 结果接口、缺测语义和示例：`contracts/README.md`。
- 论文主文件：`problem1/paper/main.tex`；编译方式见 `problem1/paper/README_COMPILE.md`。
- 提交前校验并生成论文表：

```bash
python contracts/validate_bundle.py contracts/result_bundle.json --check-paths
python contracts/validate_bundle.py contracts/result_bundle.json --emit-tex problem1/paper/generated
```

论文中的结果数字只能来自 `contracts/result_bundle.json`，不能从旧 README、聊天记录或截图抄写。

## 官方材料

- `problem/statement/2026_APMCM_Problem_A.pdf`：A 题题目。
- `problem/data/attachment1/`：Attachment 1 数据与审计记录。
- `templates/`：论文模板与提交规范。
- `2026 APMCM 论文提交规范、论文模板、承诺书/`：官方原始材料包。
- `2026年第十六届APMCM亚太地区大学生数学建模竞赛参赛纪律和论文提交方式说明.pdf`：参赛纪律。
- `MATERIALS.csv`：官方材料路径、大小与 SHA-256。

## 仓库结构

```
.
├── problem/          # 官方题目、Attachment 1 与数据审计
├── problem1/         # Q1/Q2 主线模型与结果
├── problem3/         # Q3 横州光学洪水制图
├── docs/             # 当前报告、数据说明与历史分析
├── data/             # 横州卫星影像与静态数据
├── results/          # 横州 Q2–Q4 与历史实验输出
├── templates/        # 官方论文模板
└── archive/          # 冻结历史材料，不参与当前结果
```

## 依赖与复现

- 基础依赖：`requirements.txt`
- 横州 Q2–Q4 实际运行环境：`requirements-hengzhou.lock.txt`
- 主线模型：

```bash
cd problem1
python q2_cache22.py
python q2_unet22.py
```

`q2_cache22.py` 会生成约 2.3 GB 的 `chan22.npy`，该文件不入库。

## 归档规则

`archive/` 是冻结历史，只用于审计，不参与当前训练、选型、图表或论文结论。旧模型、
旧 Attachment 1 搜索协议、旧交接文档和一次性脚本均已归档，索引见
`archive/README.md`。
