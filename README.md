# Flood Rescue Planner

2026 APMCM A 题第一问：附件影像检查与预处理。

最新版数据处理见 `problem1/README_v2.md`、`problem1/dataset_v2/`。按官方 APMCM LaTeX 模板编写的英文论文初稿见 `problem1/paper/main.tex`；模型实验与问题 2--5 尚未完成，初稿未生成可提交的 PDF。

## 文件

- `problem1/preprocessed_dataset/0001` 至 `1000`：每组包含灾前四波段光学影像、滤波后的灾后单波段 SAR，以及未修改的 label。
- `problem1/preprocessed_dataset/checklist.json`：1000 组预处理检查记录。
- `problem1/preprocessed_dataset/sar_filter_comparison.png`：六组 SAR 滤波前后对比。
- `problem1/preprocess_checklist.py`：按预处理清单批量检查和处理。
- `problem1/inspect_alignment.py`：样本 0001 的网格对齐试验。
- `problem1/alignment_check/`：对齐试验结果；该试验未应用到批量数据。

## 数据处理状态

坐标系参数对应 WGS 84；分辨率最大相对差约 5.32%，低于清单的 20% 标准。保留了各文件原有空间定位，这不意味着三种影像已经严格逐像元对齐。

SAR 使用资料中的简化 Lee 算法，窗口 5×5，处理对象是文件存储值，未进行 Sentinel-1 dB 标定。影像保存为 float32；标签保持原样。缺少 SCL/QA 文件，未执行云掩膜，也未验证云量低于 20%。光学波段名称和标签的确切语义仍待核实。

## 运行

```powershell
python -m pip install -r requirements.txt
python problem1/inspect_alignment.py
python problem1/preprocess_checklist.py
```

运行脚本需要将原始配对数据放在仓库根目录的 `paired_dataset/0001` 至 `1000` 下，文件名为 `before_s2_1001.TIF`、`after_gf3_hh_1001.TIF`、`label_1001.tif` 等（原始编号 1001–2000）。原始配对数据不包含在本次同步中。

仓库已包含预处理结果。批处理脚本在输出目录存在时会拒绝覆盖；如需重新生成，请先将现有 `problem1/preprocessed_dataset` 另行备份并移出该路径。
