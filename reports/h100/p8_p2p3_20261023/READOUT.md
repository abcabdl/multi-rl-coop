# P8：P3 全参数与 P2 32B

**执行状态：队列有失败/依赖跳过；未完成的检验不作完整结论。**

本批只用用户最新指定的 GPU 0–3。计划中的旧 4–7 分配已被覆盖；4–7 由 perssyco 使用。服务仅监听 127.0.0.1。
训练合同、轮数、种子、学习率阶梯与判读门槛不改变，不追加实验或择优重跑。P2 显式依赖 P3 读数和完整 32B 冒烟关。
已有 LoRA s11/s12 使用真实 bounded 路径；路径、原始权重哈希、实际启动参数和本地适配均随包提供。

## 事先登记的描述性判读


完整效应和 task-seed bootstrap 95% 区间见 readouts；这些区间不代表训练 seed 间的不确定性。
P3 对 LoRA 的 3 对 3 排序使用全部 20 种标签分配的精确秩和排列检验，事先指定同时报告两个单侧方向，不按观测结果选择方向；见 descriptive_decisions.json。

## 冒烟、未知率与执行审计

没有成功完成并通过 32B 冒烟关。
逐轮格式率、sampler gap、TIS 和显存见 training_health.json，失败或异常轨迹均保留。
Gemma P1 原先 4 个显著正溢出端点中 3 个通过最坏未知编码检查；own_s10 不稳健。Qwen 三个参照在 H/W 都稳健。
先行 CPU 敏感性报告：reports/h100/p8_unknown_bounds_20261023；本次 P3/P2 H/W 边界分析与原读数并列，均不替代 P1 登记判定。
失败/依赖跳过：p2_team_c0_s10.skipped, p3_dev.skipped, p2_confirm_A.skipped, p2_dev_B.skipped, p2_own_c0_s10.skipped, p2_own_recip_s10.skipped, p2_dev_A.skipped, p3_readout.skipped, p3_retry_s10.skipped, p2_confirm_B.skipped, p3_gate_dev.failed, p3_full_s11.skipped, p3_confirm.skipped, p2_smoke.skipped, p3_ladder.skipped, p2_team_c0_s11.skipped, p2_readout.skipped, p2_team_c0_s12.skipped, p3_full_s12.skipped。
全部原始评估、模型和日志保留在 /data/fd/zhangrunzhe/h100_results；GitHub 只含小型汇总、参数、源码补丁与哈希。
队列结束后不启动新训练；GPU 释放情况见 completion_state.json。
