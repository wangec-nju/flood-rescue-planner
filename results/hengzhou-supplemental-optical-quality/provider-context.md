# 补充光学校准解释的证据与限制

本目录原 report.json 为不可变的首次质量审计。本文补充公开提供方说明，不改变原观测、strict 对照或其哈希。

当前公开 Earth Search 场景 S2C_49QCF_20260703_0_L2A 与本地目录一致：processing baseline 05.12；earthsearch:boa_offset_applied=true；green/nir/swir16 的 raster:bands 则同时声明 scale=0.0001、offset=-0.1。

- 实时场景元数据：https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2C_49QCF_20260703_0_L2A
- 提供方仓库贡献者 2023-08-03 回复明确说 offset 可能在已应用时仍错误设为 -0.1，并称 “I think the boa_offset_applied is the truth”：https://github.com/Element84/earth-search/issues/9#issuecomment-1663252010
- 提供方成员 2023-11-22 回复称旧 COG 文件本身不记录 scale/offset，不能据此判断：https://github.com/Element84/earth-search/issues/9#issuecomment-1821914740
- 2026-10-27 第三方提供 COG 与 Collection 1 的同窗 DN 差为 1000 的实测案例；它涉及其他地区/场景，不能当成横州各景的独立认证：https://github.com/Element84/earth-search/issues/71#issuecomment-6455363718
- 当前官方文档仍要求依据 asset 的非零 offset 应用校准，与以上历史解释及实测疑点存在冲突：https://raw.githubusercontent.com/Element84/earth-search/main/docs/collections/sentinel-2-l2a.md

横州本地的独立采样证明 supplied indices 大多复现 (DN×0.0001−0.1) 后的比值；约 70%–78% 的 GDAL 有效像元至少一个指数超出 [-1,1]。该现象与重复偏移一致，但仅凭异常值或 boa 标志不能独立认证真实反射率；尚未做同场景原始 JP2 的像元级交叉核验。

因此新增分支明确称 raw-dn-ratio calibration sensitivity，并且仅接受所有源 scene 显式 boa_offset_applied=true。它以 item 标志已应用偏移为前提，使用 DN×0.0001、额外 offset=0；同尺度抵消后等价于 DN 的浮点比值。该分支不称官方纠正，也不称认证水体。原 supplied-index strict 分支保留为对照。

两分支都需保留 SCL 4/5/6、源 DN/GDAL 有效性与共同观测域。未知/云均不得当干；场景重叠采用同一景的三波段与 SCL 元组，不能跨景拼接不同波段。20m 到 10m 最近邻只做旧 Q23 接口兼容，不增加观测信息。
