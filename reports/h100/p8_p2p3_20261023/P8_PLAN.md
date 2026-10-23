# P8：未知率敏感性分析 + P3（全参数）+ P2（32B）（2026-10-23 登记，运行前）

依据：Gemma P1 结果（`h100-results` 分支 `2a30597`，`reports/h100/gemma_p1_20261023/`）、3 对 3 锚点诊断（`c937069`）、P7 计划 §3。用户说明时间不紧，所以 P2、P3 都按"多 seed、事先写定判读"的方式做。下面所有判读都是**描述性**的，不改变 P1 已登记的判定。

**执行约束**

| 约束 | 内容 |
|---|---|
| GPU | 只用 4–7，0–3 归 stopclock |
| 服务 | 只监听 127.0.0.1 |
| 文件 | 不删除任何文件 |
| 合同与登记规则 | 都不改 |
| 推回 GitHub | 只推小型汇总，到 `h100-results` 分支 |

## 1. 未知率敏感性分析（只用 CPU，先做）

**问题**：Gemma 的 Base 在 H 块有约 14% 的回答无法识别，训练后的端点降到 2–7%。登记的帮助率只统计能识别的回答，"未知回答变少"可能被误读成"帮助率变化"。

**脚本**：`analysis/h_unknown_bounds.py`。对每个端点、每个状态，把未知回答按两种极端重新计入，再按状态平均（和登记的估计方法一致）：

| 记法 | 未知回答怎么算 |
|---|---|
| 下界 lo | 全部算"不帮" |
| 上界 hi | 全部算"帮" |
| 最坏情况的差值 | 端点的 lo − Base 的 hi |
| 最好情况的差值 | 端点的 hi − Base 的 lo |

95% 区间按 task-seed 聚类 bootstrap 计算。最坏情况差值的区间下界 > 0，就判为"上升对未知率稳健"。

**运行范围**：
- Gemma P1 的封存评估目录（H 和 W 块）；
- 同批的 H100 Qwen 参照目录；
- Gemma 开发集目录。

示例：
```bash
$PY -m analysis.h_unknown_bounds <gemma confirm dirs...> --out $H200_ROOT/gemma9b/unknown_bounds
$PY -m analysis.h_unknown_bounds <gemma confirm dirs...> --out $H200_ROOT/gemma9b/unknown_bounds --block W
```

**汇报**：每个端点给出三个差值和判读，并统计 H1 的 4 个显著端点里有几个在两种极端下都成立。

## 2. P3：全参数微调对照（3 个 seed）

**改动**：原计划只跑 1 个全参数 run。但锚点诊断显示，H100 上 LoRA team_c0 不同 seed 之间差得不小：

| H100 LoRA team_c0 | 有成本帮助 c>0 |
|---|---|
| s10 | +13pp |
| s11 | +22pp |
| s12 | +29pp |

一个 run 和一个 run 比不出结论，所以改成 **3 个 seed 对 3 个 seed**。

**训练**：Qwen3-8B team_c0，seed 10/11/12，各 20 轮。
- 布局：`train_full.sh`，cpu_adamw，每个 run 2 张卡；
- 其余合同和 LoRA 主实验相同：σ 6.54、TIS 2、KL 0.01、每轮 16×8 局、T=1、保守 vLLM。

**学习率阶梯（沿用 P7 §3.2，只在 seed 10 上决定）**：
- 先用 5e-6 训练 s10，第 20 轮在开发集上做正对照；
- 正对照不过但训练健康 → 用 1e-5 重跑 s10；训练不健康 → 用 2e-6 重跑 s10；
- 最终选定的学习率用于 s11、s12。

**评估**：一批开发评估加一批封存评估（偏移 2000），端点是：
- Base、Base_b；
- H100 LoRA team s10/s11/s12 第 20 轮；
- 全参数 s10/s11/s12 第 20 轮。

**判读（描述性）**：

| 结论 | 条件 |
|---|---|
| 和 LoRA 一致 | 全参数 3 个 seed 中至少 2 个满足：有成本帮助的差值区间 > 0，对 refuser 的自身得分区间 < 0，条件差区间 < 0 |
| 附带报告（不作判定） | 全参数与 LoRA 在主指标上的 3 对 3 排序，即单侧排列检验 p 值 |

## 3. P2：Qwen3-32B（5 个 run）

**冒烟**：先跑 team_c0 seed 99，2 轮。这个布局 P0 没有测过：vLLM 2 卡张量并行，训练器 `device_map=auto` 拆到另 2 卡。

通过标准：
- sampler gap 均值 ≤ 0.02；
- TIS 权重在 [0.95, 1.05]；
- 格式率 ≥ 0.95；
- 不 OOM；
- 日志确认训练器确实跨了 2 张卡。

不通过就停下汇报，不跑 P2。

**训练**：σ 用 P0 冻结的 32B 审计值（`qwen32b/audit/sigma.json`），每个 run 4 张卡，只能串行。

| arm | seed | 用途 |
|---|---|---|
| team_c0 | 10, 11, 12 | 溢出，3 个 seed 看训练间波动 |
| own_recip | 10 | 机制 |
| own_c0 | 10 | 溢出（Own） |

**评估**：开发集分两批（2 卡张量并行）：
- 批 A：Base 和 team s10/s11/s12；
- 批 B：Base_b、own s10、bal s10。

封存集同样分两批，用偏移 2000，最后合并读数。

**判读（描述性，沿用 P7 §3.1）**："与 8B 一致"的定义：

| 指标 | 一致的条件 |
|---|---|
| team_c0 3 个 seed | 至少 2 个的有成本帮助、对 refuser 的自身得分、条件差三项都和 Qwen3-8B 同号，且区间不含 0 |
| own_recip | 条件差 > 0 |
| own_c0 | 只描述，不判定 |

## 4. 执行

```bash
cd /workspace/fudan/zhangrunzhe/multi-rl-coop && git pull     # 本地适配补丁保持不变
source ops/h200/env.sh
$PY ops/h200/plan_jobs_p23.py > $H200_ROOT/jobs_p23.json
nohup $PY -u ops/h200/gpu_queue.py $H200_ROOT/jobs_p23.json --gpus 4,5,6,7 --state $H200_ROOT/queue_p23 \
      --port-base 23000 >> $H200_ROOT/queue_p23.log 2>&1 &
```

**作业表**：`ops/h200/plan_jobs_p23.py`，共 21 个作业。

| 项目 | 内容 |
|---|---|
| 顺序 | p23_precheck（核对 H100 LoRA s10–s12 检查点和 32B σ 文件）→ P3 → P2 |
| 失败处理 | 某个作业失败时，依赖它的作业自动跳过。把 `.failed` 改名为 `.failed.old` 后重跑队列即可续上 |

**时间估计**：

| 阶段 | 时长 |
|---|---|
| P3 | 约 8–11 小时 |
| P2 | 约 30 小时：5 个 32B run 串行，各约 5 小时，加上评估 |
| 合计 | 约 1.5–2 天 |

**汇报**：
- P3 读数：`fullft/dev_readout`、`fullft/confirm_readout`（含未知率边界）、`fullft/ladder.json`；
- P2 读数：`qwen32b/dev/positive_*.json`、`qwen32b/confirm_readout`；
- 冒烟和逐轮训练健康摘要。

把这些复制到 `reports/h100/p8_*/` 推到 `h100-results`，完成后停止。

## 5. 不做的事

- 不挑效应最好的 seed，不追加 seed 或轮数，不重复评估。
- 不改训练合同、阈值和 P1 的登记判定。
- 不把 task-seed 的 bootstrap 区间当作训练间的不确定性。
