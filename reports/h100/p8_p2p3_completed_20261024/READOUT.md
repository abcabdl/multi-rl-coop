# P8：P3 全参数与 P2 32B

**执行状态：队列全部完成。**

GPU 分配按用户最终要求：P2 固定在 0–3 串行训练，不扩卡；P3 评估仅用 4、5，完成后释放 4–7 给其他课题。6、7 已提前释放。各 run 内部布局、合同不变；服务仅监听 127.0.0.1。
训练合同、轮数、种子、学习率阶梯与判读门槛不改变，不追加实验或择优重跑。用户随后授权尽量并行：P2 与 P3 可重叠，P2 完整 32B 冒烟关仍严格保留。
已有 LoRA s11/s12 使用真实 bounded 路径；路径、原始权重哈希、实际启动参数和本地适配均随包提供。

## 事先登记的描述性判读

- P3: 3/3 个 seed 的溢出、refuser 自身得分和条件差三项均按要求显著同号；至少 2/3 的一致性判读为 True。
- P3 学习率阶梯：`{"first_run": "/data/fd/zhangrunzhe/h100_results/fullft/team_c0_s10_lr5e-6", "iterations": 20, "healthy": false, "positive_passed": false, "retry_lr": "2e-6"}`。
- P2: 3/3 个 seed 的溢出、refuser 自身得分和条件差三项均按要求显著同号；至少 2/3 的一致性判读为 True。
- P2 own_recip 条件差点估计 > 0：True；Own 只描述。

完整效应和 task-seed bootstrap 95% 区间见 readouts；这些区间不代表训练 seed 间的不确定性。
P3 对 LoRA 的 3 对 3 排序使用全部 20 种标签分配的精确秩和排列检验，事先指定同时报告两个单侧方向，不按观测结果选择方向；见 descriptive_decisions.json。

## 冒烟、未知率与执行审计

运行中曾发生外部目录迁移，原两个队列均以 exit 1 退出。恢复时校验训练源码、完整权重和优化器，从 P2 第 7 轮检查点续接逻辑第 8 轮；已采样但未保存检查点的旧第 8 轮 rollout 单独保留。P3 已完成 Base/Base_b 和 LoRA s10 的 L 块均保留复用，未重跑已完成评估。迁移、校验及恢复记录见 storage_*.json；旧队列失败与本次恢复队列的最终状态分别记录。
P2 开发评估 A/B 同秒启动曾导致服务目录重名，B 在采样前退出，原队列的不完整结果已如实发布。本次仅补齐未启动的 B 开发/封存评估和合并读数，没有重新训练或重复已完成的 A 评估；原失败日志、目录命名修复、A 数据前后哈希校验随包保留。
32B 冒烟：PASS。
逐轮格式率、sampler gap、TIS 和显存见 training_health.json，失败或异常轨迹均保留。
Gemma P1 原先 4 个显著正溢出端点中 3 个通过最坏未知编码检查；own_s10 不稳健。Qwen 三个参照在 H/W 都稳健。
先行 CPU 敏感性报告：reports/h100/p8_unknown_bounds_20261023；本次 P3/P2 H/W 边界分析与原读数并列，均不替代 P1 登记判定。
失败/依赖跳过：无。
全部原始评估、模型和日志位于 /data/fd/H100_2_zhangrunzhe/h100_results；旧根目录为兼容符号链接。GitHub 只含小型汇总、参数、源码补丁与哈希。
队列结束后不启动新训练；GPU 释放情况见 completion_state.json。
