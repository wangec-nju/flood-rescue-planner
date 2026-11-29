# 横州补充遥感数据（2026 年 6–8 月）

研究区采用现有 grid.json（EPSG:32649，x 272290–359050，y 2486780–2560770）。经纬度外接框约为 108.7761–109.6299°E、22.4722–23.1498°N。目录检索以外接框查询，覆盖率在 UTM 网格上计算。

- Sentinel-2 L2A：在 Earth Search、Microsoft Planetary Computer 和 Copernicus Data Space 三个目录中核对场景。observations/sentinel2/scl/ 按日期保存研究区的 20 米 SCL 裁片。SCL 取 4（植被）、5（裸地/建成区）、6（水体）算晴空比例，20 米网格统计，图幅重叠按并集处理。
- 6 月 25 日至 7 月 5 日：无整景云量低于 50% 的场景。对不满足该条件的候选也实读 SCL，合起来晴空约 27.5%；7 月 3 日单日约 26.9%。
- 7 月 5 日至 11 日：7 月 5 日 8 景、7 月 8 日 6 景、7 月 10 日 2 景。7 月 5 日与 8 日无 SCL 4/5/6 像元，7 月 10 日约 11.5%。
- 8 月 1 日至 25 日：低于 30% 整景云量的有 8 月 9 日 2 景和 8 月 12 日 6 景。两日晴空覆盖分别约 43.3% 和 88.2%。
- Sentinel-1：在 Microsoft Planetary Computer RTC、Copernicus GRD 和 NASA ASF GRD/OPERA RTC 检出 6 月 27 日和 7 月 4 日的已有过境。7 月 5 日至 10 日未查到覆盖该研究区的 VV/VH 影像。
- GFM：benchmarks/gfm/scenes/ 保存 EODC STAC 场景裁片；benchmarks/gfm/daily/ 是 UTM 49N 20 米每日并集，0 为无洪水、1 为洪水、255 为 NoData。7 月 4 日、16 日和 28 日分别约 99.1%、99.9%、99.9% 有效，洪水像元面积分别为 0.7308、3.9900、1.3312 km²。7 月 10、11、21、22、23 日虽有目录条目，目标网格实际全为 NoData。比较其他模型时应另考虑 exclusion_mask、advisory_flags、AOI 与共同有效区。
- EMS Rapid Mapping：公开激活记录中未找到与 2026 年 7 月横州洪水匹配的激活。

coverage.json 保存覆盖率，s2_pre_clear_union.json 保存灾前多日晴空并集，gfm_daily_stats.json 保存逐日 GFM 统计。其他 JSON 是原始目录查询记录。上述目录均相对于 data/hengzhou。
