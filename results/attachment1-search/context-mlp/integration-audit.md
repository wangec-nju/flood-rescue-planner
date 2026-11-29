# Context-MLP 接入审计与待办

状态：设计阶段，未准入、未拟合。现有训练器、协议和运行中控制器均保持原样。

## 控制与来源

- 配方来源固定为已核验的完整基础库：每个分支自己的可行原生MLP排序首项，只允许原8/32/64检查点。目前四个分支均是fast@32/regional。来源阈值不能复制给新模型，新模型仍须独立内层交叉校准。
- 原始raw5-pooled MLP是受控实验参考；搜索可行性守卫仍是原树基线，不能替换。
- 融合库父本使用完整、独立核验后的监督量库。配方来源与融合库父本是两条不同的来源链，分别固定路径与SHA。
- DRAFT变为正式冻结协议后，重新执行输入等价验证并产生新回执；不得把旧DRAFT回执伪装成新协议证据。
- 继承校验必须拒绝同配方但不同父架构、缺失分支、以final代替其他分支、参考或arm的父配置不一致。

## 前半程

新增独立的准入、训练、封存、独立预测核验和内层选择入口，止于诊断。原[监督量控制器](/home/ojuis/flood-rescue-planner/tools/run_search_after_admission.py)本来在预算诊断后停止，不包含外折，继续保持不动。新任务必须等计算槽空闲，不能另开第三训练任务。

当前设计3个arm、3种子、8/32/64检查点：9个均值候选、27个种子分数数组、45个域/种子/检查点权重文件。原始参考直接复用，禁止少种子均值或把6个专家混为一个均值。专家先按tile区域选每个种子的对应域，再对3个种子用float64均值转float32。

[通用选择器](/home/ojuis/flood-rescue-planner/tools/search_selection.py)可接受显式分支准入和正有限complexity的新family，但不会检查新协议或新family完整性。调用前必须验证完整9候选、独立核验回执、各分支来源及父库不变。其原生网络续训和ensemble提案仍只针对原base，不会自动为新family生成准入。

新封存必须保留父库全部score entries、sources、model_files和分支准入前缀，重新核验父文件、模型及分数SHA，只追加新family。新数值核验要覆盖所有域/种子/检查点；45维上下文只能使用完整影像和input_mask，不能使用标签valid、标签值或patch边界统计。需要交换专家、伪均值、少seed/domain/epoch、父库变化、错误分支、错误统计域及提前外折的反例。

## 后半程必须独立适配

[原全图预测器](/home/ojuis/flood-rescue-planner/tools/predict_supervision_full.py)的family、父库、资源加载、模型初始化、stage与输出目录均有固定检查，会拒绝新family。需要新的context/plan/resources、专家路由及推理实现；旧family可委托原资源和数值函数，新family不可伪装成旧类型，也不可通过运行时monkeypatch绕过证据。

[原评估器](/home/ojuis/flood-rescue-planner/tools/evaluate_supervision_full.py)的CountCollector/select_branch及数值流程可复用，但新wrapper要记录真正的新stage、新协议、helper来源和冻结文件。独立验证器要新证据入口，只复用[独立布尔指标原语](/home/ojuis/flood-rescue-planner/tools/verify_search_full.py)，不导入评估器的counts或metrics。

[空间不确定性报告](/home/ojuis/flood-rescue-planner/tools/report_search_spatial_uncertainty.py)和[案例图工具](/home/ojuis/flood-rescue-planner/tools/plot_search_oof_cases.py)的数学/选例/渲染可复用，原provenance入口仍绑定旧stage，须新适配。

[模型导出器](/home/ojuis/flood-rescue-planner/tools/export_search_model.py)的证据门与runtime不支持45维及双域。新导出必须处理2域×3种子和显式region；纯context-MLP也需要features/local_stats/scipy，不能仅在有树时打包这些依赖。若最终赢家仍为旧family，可在新证据门通过后复用旧writer的数值路径，原CLI不能直接接受新stage。

## 解释边界

wide=176；raw5参数32385，45维39425。三种子complexity分别为118275、194310、236550，仅作既定同分排序。专家模式改变每个模型的更新次数和总存储量，不能解释为完全等算力的纯因果实验。现有真实训练等价证明覆盖1142 patches、292352点；尚无新模型训练结果。
