# 本轮按计划执行结果：初步证据与固定LR探针

2026-10-04。仍处Phase4开发验证，正式Phase5未开始。P0/P1和一次P2均完成；当前无运行或排队GPU实验。

| 工作 | 完成状态 | 结果 |
|---|---|---|
| 统一端点/暴露/覆盖 | 73覆盖格子，历史来源哈希校验 | 干净c0固定10与三个SFT分列，跨后端Base4/96变化保留 |
| 技能与帮助分解 | Solo/AutoFulfill/Full、共同完成、首次/整局/实际成本 | SFT Full共同完成1/16→14–16/16，AutoFulfill2/16→1/16；c0 T0共同完成5/16→Own4/16、Team5/16 |
| 成本存档诊断 | 全10轮梯度/实际turn覆盖/optimizer/实存weights | 非零signal、504tensor更新、optimizer2/10步准确，不是未执行更新 |
| 固定两轮lr探针 | 512训练+320目标+48健康，全回放 | 实际更新约加倍；两项主要收益对比均未分辨改善 |
| 镜像/资源闭环 | 89份探针证据逐SHA256一致 | 两卡occupy各21829MiB；旧端点不变 |

## 三个研究问题目前支持多少

1. 溢出：SFT零保留成本训练后，正成本首次帮助相对Base约+43–57pp，Refuser实际付出每局增加+4.125–5.625，三个训练seed有初步支持。干净c0 RL虽在T1训练匹配目标上改善收益，帮助溢出与Team−Own调节尚未确认；不是已证明等价或无效。
2. 分解：SFT原Full流程技能和帮助行为都明显提高，但自动辅助流程泛化失败。c0 T1自身完成25%→33.3%，Own自身+.891、Team团队+.997，完成贡献主要解释增益；T0技能没有一致提高。成本RL目标学习仍弱。
3. 迁移：SFT首次帮助增量在warehouse包装有初步保留。Refuser只是已见伙伴在新状态下的参照；训练未见Defector上的增量不稳定、Base已高。RL来源帮助效应弱，不报保留比。没有合格未见LLM身份或完整新任务机制结果。

## 本次新增小探针

| 预定主要对比 | 得分变化 | 95%任务seed探索区间 |
|---|---:|---:|
| Own6−Own3自身收益 | +0.0078 | [−0.5078,+0.5938] |
| Team6−Team3团队收益 | −0.2813 | [−1.3438,+0.5313] |

两臂同Base/seed1初始化、同任务生成流，只有训练合同lr3e-6→6e-6；实际训练回复随机、不共用噪声。optimizer及实存BA更新证实扰动生效（约1.95/2.02倍）。两项主要区间跨零，不选择6e-6、不继续扫描。Own6−Base的次要团队收益+.75、区间[.328,1.211]如实保留，不改预定Own自身目标。区间条件于单训练seed，不包含训练随机性总体；所有结论为开发探索。

下一步重心回到固定c0主问题：先明确实质效应边界、精度和一次独立复核设计。原seed1固定10结果持续进入主表；直接成本探针的弱结果不能抹去它。不恢复已取消seed2、不自动加seed、不启动正式Phase5。

[统一证据](../results/unified_evidence_20261004/REPORT.md) · [详细技能/帮助分解](../results/unified_evidence_20261004/skill_help_decomposition.md) · [共同完成](../results/unified_evidence_20261004/joint_completion.md) · [成本响应](../results/unified_evidence_20261004/cost_response/REPORT.md) · [新LR结果](../results/guarded_lr_probe2_20261004/REPORT.md) · [判读与闭环](../results/guarded_lr_probe2_20261004/interpretation.md)
