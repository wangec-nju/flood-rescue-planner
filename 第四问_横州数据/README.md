# A 题第四问｜横州暴露数据包

整理日期：2026-11-27（Asia/Shanghai）。这是**资料与底图**，不是已经计算好的淹没人口、受损建筑数或安置能力。丙负责第四问；甲尚需交付第三问的真实新增淹没区及共同有效观测区。

## 先看结论

| 类别 | 现有文件 / 状态 | 必须保留的限制 |
|---|---|---|
| 人口 | `raw/worldpop/chn_pop_2026_CN_100m_R2025A_v1.tif`；可直接读取的区域裁片 `processed/hengzhou_worldpop_2026_bbox5km.tif` | 2026 年**模型预测**、事前制作的 R2025A v1 alpha；单位是**人/像元**，不是人/平方公里；NoData 为 `-99999`。不是灾日实测人口。 |
| 行政边界 | `processed/hengxian_2015_boundary_REFERENCE.geojson` | 广西天地图 2015 年**横县**旧界，PAC 450127000000；现势**横州市**代码 450181000000 已核实，但**尚未取得核准的现势矢量边界**。不可将旧界冒充 2026 年法定边界。 |
| 道路 | `processed/roads_osm_bbox.geojson`，`processed/roads_osm_INTERSECTS_2015county_REFERENCE.geojson` | Geofabrik 2026-11-27 OSM 快照：6612 条/段在参考框内，2249 条/段碰到旧界；事件后数据，不保证覆盖/通行状况。 |
| 建筑 | **主候选**：`processed/buildings_overture_bbox.geojson`（657162 个框内要素）、`processed/buildings_overture_INTERSECTS_2015county_REFERENCE.geojson`（**260731 个与旧界相交**）；另附 OSM 参照层 | Overture 2026-11 发布，横州主要源自**2023 年公开的东亚建筑机器学习轮廓**，没有逐栋拍摄日期；可能有误检/漏检，且新发布晚于灾情。OSM 旧界内仅 315 个，不可与 Overture **相加**。两者均非灾日核定建筑总数。 |
| 医疗机构 | `processed/medical_facilities_government_map_WGS84_APPROX.geojson` + 同名 CSV（21 处）；`processed/medical_facilities_nanning_2025_subset.csv`（18 项） | 21 个位置来自市政府政务地图原始 BD09 标记，照其网页脚本近似转换；**不是实测建筑入口**。卫健委 18 项是 2025 年助产/救治名录的横州子集，不是另加 18 个。两处资料个别地址有差异。 |
| 安置场所 | `processed/shelter_sites_reported_with_2_school_MAP_CANDIDATES.csv`：5 处报道记录；`processed/shelter_school_markers_2_APPROX.geojson` | 两所学校位置来自政府学校地图的校园标记，**并非安置房间精确位置**；其余 3 处无经核实坐标。不是完整、现行的官方避难场所名录，也没有可证实容量。 |

上述“旧界内”均仅指**地物与 2015 年参考多边形相交**；随附道路、建筑几何没有沿旧边界裁切。框选范围比旧界约多 0.05°，也不是甲最终定义的灾害研究区。

## 文件夹结构

- `raw/worldpop/`：原始中国人口 GeoTIFF 的独立副本；与本地已核验源文件 SHA-256 一致。
- `raw/geofabrik/`：广西 OSM GeoPackage ZIP 原档和解压档；保留道路、建筑及 POI 原始属性与下载说明。
- `raw/official/`：统计公报、民政区划、广西边界图层、政务地图（医疗与学校）以及灾时报道的**原始网页快照**；`acquisition.json`/附加 `.source.json` 记下载网址和哈希。
- `raw/overture/`：2026-11-18 Overture 建筑主题的官方 STAC 索引和**与横州相交的唯一 GeoParquet 分片原档**；参见 `source_info.json`。该原档覆盖远大于横州的范围，不能把 491 万条分片要素算作本市数量。
- `processed/`：带明示限制的横州人口窗口、旧界、Overture/OSM 要素、医疗点、安置点证据和质量检查；GeoJSON 几何采用 WGS84 经纬度。
- `scripts/`：来源抓取与可复现的转换脚本。依赖 Python 及 numpy、tifffile、imagecodecs、Pillow、lxml、shapely；建筑分片提取另外需要 pyarrow。已有结果可以直接用 QGIS 查看，不必先跑脚本。
- `input_from_甲/`：第三问交付接口，当前**没有真实洪水掩膜**。
- `SHA256SUMS.txt`：本文件夹所带文件的 SHA-256 列表（不列自己）。

## 来源、时间与使用边界

1. [WorldPop China 2026 产品页](https://hub.worldpop.org/geodata/summary?id=72928)：R2025A v1，3 角秒格网，WGS84，人数/像元。源文件 920795037 字节，SHA-256 `ca74e52f5862ddcc90ba0e2b5a31159c2d407af68664b2bc29d55e72b8b5248f`；只对横州附近的 **902 × 1111** 像元做了独立裁片，原始大图未重采样。WorldPop 页面说明其授权与基于 OSM 等输入时的特别条件；公开派生数据前应核对具体授权/署名。
2. [广西天地图县界图层](https://guangxi.tianditu.gov.cn/arcgis/rest/services/gxcitycountybl/MapServer/3)：所获记录标为 **横县**、`ELEMSTIME=20150630`。GeoJSON 按其原始 EPSG:4490 经纬度直接保存为常用 WGS84 经纬度，没有做严格基准转换；在 100 米人口尺度可作参考，不可用于边界法律判定。[民政部区划](https://dmfw.mca.gov.cn/9095/xzqh/getList?code=45)确认横州市现行代码 450181。
3. [横州市 2025 年统计公报](https://www.gxhx.gov.cn/sj/tjgb/t6647673.html)：常住人口 **91.14 万**；用完整 2015 旧界对 WorldPop 非负像元做粗略中心点汇总约 **89.93 万**，与 2025 常住人口相差 **−1.33%**。只检验数量级，不证明空间分配准确、年份一致或旧界现势有效。详见 `processed/population_sanity_check_2015county.json`。
4. [Geofabrik 广西 OSM 免费 GeoPackage](https://download.geofabrik.de/asia/china/guangxi.html)：ZIP 服务器最后修改时间 2026-11-27 04:23 UTC；OSM 数据遵守 [ODbL 1.0](https://www.openstreetmap.org/copyright)，图表及共享数据库要署名。道路、建筑来自 OSM 编辑，不可解释为灾日损毁/淹没状态。OSM 建筑缺口极大，见表格。
5. [Overture 2026-11-18 建筑发布说明](https://docs.overturemaps.org/blog/2026/11/18/release-notes/)及[建筑数据与许可说明](https://docs.overturemaps.org/guides/buildings/)：原始分片 4,912,869 条、与旧县界相交 260,731 条，框内 657,162 条。旧界内建筑的绝大多数来源标注为 [东亚建筑足迹 Zenodo DOI:10.5281/zenodo.8174931](https://zenodo.org/records/8174931)（2023 年公开，CC BY 4.0），少量来自 OSM；**整个 Overture 建筑主题是 ODbL**，需署名 OpenStreetMap contributors、Overture Maps Foundation 及原始东亚数据作者，并保留每条 `sources`。原始模型无逐栋影像日期；2026-11 发布也晚于 2026-07 灾情。不能把轮廓总数当成无误差的 2026 建筑普查数据。
6. [横州市政府政务地图医疗机构](https://www.gxhx.gov.cn/zwdt/ylws_59671/)列出 21 处，页面 `data-coordinate` 为 BD09，经页面脚本转 WGS84；由地址、标记和旧界的交叉校验，不等于地面测绘。 [南宁市卫健委 2025 年助产/救治名录](https://wjw.nanning.gov.cn/tzgg/t6544778.html)于 2026-01-26 发布，横州 18 项；5 处地址写法或位置存在差异、其中 3 处涉及门牌号或街道差异，详见 `processed/medical_address_crosscheck_UNRESOLVED.csv`，不擅自判断灾时真值。
7. 安置场所“已报道”证据来自 [横州市政府 2026-07-07 报道](https://www.gxhx.gov.cn/yw/hzsyw/2026nhzsyw/t6677126.html)、[新华网 2026-07-07 现场报道](https://www.news.cn/20260707/c0143eca56934184811e31d613a51c34/c.html)和 [南宁市政府 2026-07-08 报道](https://www.nanning.gov.cn/ywzx/tpxw/t6677270.html)；学校定位取自[横州市政府初中地图](https://www.gxhx.gov.cn/zwdt/jyzy/cz/)。**不能**推断其他学校也是安置点、容量为多少、现在是否还能接纳人员。

## 丙进行第四问时怎么用

- 等甲给出新增淹没区 `N = 灾后水体 − 灾前水体` 以及同一范围内的**有效观测掩膜**；记录时点、像元尺寸和质量控制。只在甲确认的空间范围叠加，不把旧县界或全国人口直接当成洪水范围。
- 人口裁片 CRS 为 EPSG:4326，带 `-99999` NoData；遮蔽该值，检查约束型 WorldPop 有效/无效像元语义，不把它当作负人口或不经声明擅自转成零。若发生格网重对齐，应按**守恒人数**原则汇总，部分相交像元按面积比例估计并报告误差（居住空间未必在像元内均匀）。输出名称用“**估计暴露人口**”，不是被困人数。
- 医疗点和已定位的两处学校只能做**地图标记级**的与淹水相交/接近评估，考虑位置误差与设施进出路；另三处场所不应偷偷分配经纬度。道路是否畅通还需另有事件证据。
- 建筑优先用 **Overture 东亚建筑轮廓混合源**统计“与新淹没区相交的**已识别建筑轮廓数**”，给出建筑检测和边界误差、分时点敏感性；OSM 稀疏层仅辅助核对，**不可与 Overture 相加**。建筑轮廓与水体略微接触可造成误判，建议按相交面积/接触长度阈值做敏感性检查；不能直接报告成全市核定受损房屋数。
- 与甲乙衔接时，用第四问新定义且**有实际横州几何**的单元 ID；第一问 `sample_id=1001…2000` 是外地遥感图块编号，不能直接空间关联。确定单元边界和主键后再输出 `unit_id, exposure_est_people, facility_count, road_length_m, data_coverage_flag` 给乙。

**缺口清单（不可伪造）：**现势横州市法定矢量界；甲的真实洪水及有效区；经过本地实测验证的完整建筑清单（现有 26 万为模型轮廓）；完整有容量的避险场所名录；设施灾日营业/通达状态。在这些条件补齐前，建筑等结果须注明来源与模型误差，不能称为实测灾损。
