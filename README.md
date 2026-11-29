# Flood Rescue Planner · APMCM 2026 A 题资料库

围绕「基于遥感影像的洪涝灾害识别、评估与应急救援优化」整理的五类材料。上游原交接说明完整保留在[UPSTREAM_HANDOFF.md](UPSTREAM_HANDOFF.md)，原有代码与数据提交历史继续保留：

1. **题意与思路**：从 B 站讲解视频重构的五问链条，标注了待核实项。
2. **四问详细解答**：Q2–Q4 的模型、公式、求解步骤与验证方案（Q1 在原思路文档与子问题拆分中）。
3. **子问题拆分**：把 Q1–Q4 拆成 31 个可独立验证的子问题。
4. **文献支撑**：24 篇已下载、可解析的论文，按子问题摘取可用方法，并汇总成对方案的修改。
5. **官方题目与附件**：A 题题目、1000 组训练瓦片、论文模板与提交规范，见 `problem/` 与 `templates/`。

> **最新实测**：已完成官方Attachment 1六方法空间对照、2124张预测独立复核和空间分块bootstrap，见[官方附件实测报告](docs/真实数据验证-Attachment1.md)。主测试168幅，原始光学+SAR融合F1=0.5434，SAR阈值=0.3159；逐瓦片面积MAE下降48.0%。增加上下文的额外增益未获区间支持。标签具体语义仍未知，结果不是新增淹没真值认证。元数据和此前审计的更正见[数据字典](problem/README.md)及[对齐说明](docs/官方A题与附件核对.md)。另有[Sen1Floods11外部基准](docs/真实数据验证-Sen1Floods11.md)，不能与本附件分数直接对比。横州影像、2026年WorldPop人口和四个Release大影像现已获取；数据接入与计算状态见[横州操作说明](docs/横州数据接入与运行.md)。行政边界、医院和避难设施等资料尚未补齐。

西部表现差的后续实测诊断见[错误归因报告](docs/西部错误归因-Attachment1.md)：已量化类别/特征分布变化、暗区混淆和高分失准；单独调整阈值收益有限，真实地物与标签政策原因仍待独立核查。

**当前实施选型已确定**：多尺度45维特征＋东西区LightGBM专家，255叶1600轮、负类权重2、附件阈值0.72。按用户要求停止继续扩大候选；保留全部实验与未完成记录，不声称预算已饱和。已按此路线重写[Q2—Q4具体方案](docs/题目2-3-4-解答总览.md)，并提供[固定模型复现说明](docs/固定模型复现与Q234运行.md)、[模型交付索引](results/selected-lightgbm/delivery-v2.json)及[跨题计算核心](tools/flood_assessment_core.py)。模型输入语义与横州适用性仍须核验；没有虚构目标区面积或排名。

历史搜索覆盖与实测依据见[模型搜索记录](docs/持续模型搜索-Attachment1.md)：完整基础库153候选、三种网络及配对技术分析；其开发选型成绩不能与下述早期独立测试成绩直接比较。

第一轮模型结构对照已完成，见[7种结构、12次训练的实测报告](docs/模型结构对照-Attachment1.md)。在新的298幅fit/98幅内部校准/146幅已见外层对照下，树叶数15→63使西部F1从0.2650提高到0.2887；当前小型CNN/U-Net未获额外优势。全部模型共享152576个监督像元，2928张概率图通过独立复核。这是探索性结构比较，不能与原主测试成绩直接相减。

官方附件入口：[冻结协议](attachment1_protocol.json) · [训练脚本](tools/run_attachment1.py) · [独立验证器](tools/verify_attachment1.py) · [结果汇总](results/attachment1-spatial/summary.csv) · [复核收据](results/attachment1-spatial/verification.json)。

代码入口：[下载数据](tools/download_benchmark.py) · [训练与评价](tools/run_benchmark.py) · [独立结果复核](tools/verify_benchmark_results.py) · [实验协议](benchmark_protocol.json) · [依赖版本](requirements-benchmark.lock.txt)。

## 目录

```
.
├── problem/                         # A 题题目、Attachment 1 与审计
│   ├── statement/                   # 题目 PDF（5 页）
│   └── data/attachment1/            # 1000 组瓦片、tile_index.csv、audit.json
├── templates/                       # 论文模板与提交规范
├── MATERIALS.csv                    # 18 个官方文件的大小与 SHA-256
├── APMCM2026-A-思路文档.md          # 视频题意重构（五问链条、陷阱、待核实清单）
├── docs/
│   ├── 官方A题与附件核对.md         # 官方材料与旧视频解答的逐项差异
│   ├── 题目2-3-4-解答总览.md        # 详细解答的入口、纠错与资料清单
│   ├── 问题2-多源融合与洪水分级.md
│   ├── 问题3-跨域迁移与洪峰情景.md
│   ├── 问题4-乡镇灾情评价与稳健排序.md
│   ├── 子问题拆分.md                # 31 个子问题：要回答什么、交付什么、对应文献
│   ├── 文献清单.md                  # 24 篇的元数据、本地路径、未纳入原因
│   ├── 文献摘取-q1.md … q4.md       # 逐子问题摘取公式/参数/失效模式
│   ├── 文献摘取-补充.md             # 多时相融合、AHP、熵权-TOPSIS、博弈赋权
│   └── 文献补充思路-总览.md         # 九处方案修改 + 新增实验 + 引用纪律
├── papers/
│   ├── q1/ … q4/                    # 24 篇 PDF（已校验文件头与首页标题）
│   ├── txt/                         # 解析文本（供检索与复核）
│   └── manifest.json                # 页数、字符数、首页摘要
└── tools/                           # 数据审计、检索、下载、PDF 转文本脚本
```

## 建议阅读顺序

1. [官方题目与附件说明](problem/README.md)：先确认 A 题实际给了什么数据、标签是什么。
2. [官方题目与附件核对](docs/官方A题与附件核对.md)：看哪些旧结论仍成立、哪些必须改。
3. [原思路文档](APMCM2026-A-思路文档.md)：五问如何串成一条信息链。
4. [子问题拆分](docs/子问题拆分.md)：把每问落到可判定的子问题。
5. [Q2](docs/问题2-多源融合与洪水分级.md) / [Q3](docs/问题3-跨域迁移与洪峰情景.md) / [Q4](docs/问题4-乡镇灾情评价与稳健排序.md)：看具体模型与验证方案。
6. [文献补充思路](docs/文献补充思路-总览.md)：看文献如何改方案、还缺什么。
7. 需要原文时查[文献清单](docs/文献清单.md)，PDF 在 `papers/`，摘取在 `docs/文献摘取-*.md`。

## 文献使用与复核

- 24 篇全部通过 `%PDF-` 文件头、可解析页数与首页标题核对；未通过的下载已删除，未列入清单。
- 文本由 `pypdf` 解析到 `papers/txt/`，摘取中的数字均可回查原文。
- 引用时区分「作者在其数据集报告」与「本项目结果」；预印本（arXiv、bioRxiv）标注版本。
- 已知原文自相矛盾处（FLoRA 的 PSNR、模糊 VIKOR 的 Q 方向、AHP 的 Rank 列、博弈赋权的 α、路网失效的介数指数、S1/S2 暴露的道路里程）已在摘取与总览中标注，引用时选一个口径。

## 复现工具

```bash
# 安装 PDF 解析依赖（项目内虚拟环境）
python3 -m venv .venv && .venv/bin/pip install pypdf
# PDF → 文本
.venv/bin/python tools/pdf_to_text.py
```

检索脚本 `tools/find_papers.py` 走 OpenAlex 开放获取接口；下载脚本 `tools/fetch_papers*.py` 保留实际使用的 URL，便于核对来源。
