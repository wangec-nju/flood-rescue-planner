# 附件一开发集：ESA WorldCover 2021 地类来源

本目录为固定的146张已见开发切片提供独立年度土地覆盖产品。它不是地类逐像素真值；附件事件日期未知，也不证明2021年地类与事件时刻一致。此目录不含洪水标签数组、模型预测或测试/缓冲样本。

来源：ESA WorldCover 2021 v200，官方数据说明 https://esa-worldcover.org/en/data-access 。官方报告总体准确率76.7%，不代表本研究区或各类别准确率。引用：Zanaga et al. (2022), ESA WorldCover 10 m 2021 v200, https://doi.org/10.5281/zenodo.7254221 。© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium。CC BY 4.0。

## 文件与复现

- `manifest.json`：固定划分和元数据SHA256、来源及原生裁剪SHA256、逐tile输入索引/类别计数/配准元数据/平移敏感性。
- `native/`：两个官方COG的原生分辨率裁剪及来源JSON。裁剪由开发集包络向四边各加0.001度（本区约95米以上），按原生像元边界向外取整。HTTP对象版本id缺省为null时表示服务未返回，ETag不是SHA256。
- `tiles/wc_<id>.tif`：严格对应当前标签栅格元数据的最近邻土地覆盖图。仅打开开发集标签头以取得CRS/affine/shape，没有读取标签像素。标签文件哈希来自已有split声明，没有重新读文件计算。

运行 `.venv/bin/python tools/fetch_attachment1_worldcover.py`。已有原生裁剪会核验缓存SHA256、splitSHA256与远端ETag后复用。结果保持原146张列表；`scale_anomaly_val_ids`显式记录异常项，逐tile也带标记。

## 类别编码

| 码 | 含义 |
|---|---|
| 0 | 缺测/无覆盖（不可归入裸地） |
| 10 | 树木覆盖 |
| 20 | 灌木地 |
| 30 | 草地 |
| 40 | 耕地 |
| 50 | 建成区 |
| 60 | 裸地/稀疏植被 |
| 70 | 冰雪 |
| 80 | 常年水体 |
| 90 | 草本湿地 |
| 95 | 红树林 |
| 100 | 苔藓和地衣 |

## 平移与面积分析接口

逐tile的`sourcegrid.path`指向原生裁剪，`local_source_window`为其中带3像元余量的局部窗口。可复用脚本的`warp`函数，将原生affine乘以像元平移`Affine.translation(dx,dy)`，其中dx/dy取-1、0、1。正dx向东，正dy向南；目标标签网格不变，重采样恒为nearest。`shift_sensitivity`记录八个非零平移下的变类像元数、共同有效像元数、共同有效变类数和缺测数；基准图是零平移。后续应固定预测与二值参考标签，在这九种地类网格下计算同一评价域的FP/FN面积，不能重调模型。

像元处于EPSG:4326，面积计算需按目标网格使用WGS84测地面积，不能把每像元固定成100平方米。类别0需单列缺测；当类别内真实正面积为0时，相对面积偏差无定义，应报告绝对FP面积。
