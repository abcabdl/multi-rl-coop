# 交接给实验执行方（GPT）：Multi-RL V2.1

日期：2026-09-30。分工：**你负责实现和运行实验**；Claude 负责计划、查新、审阅每道关的报告、写作。
权威计划是 `coop/refine-logs/PLAN_V2_20260930.md`（V2.1）。本文件是它的执行摘要；两者冲突时以计划为准，并把冲突告诉用户。

## 1. 研究问题与贡献（一句话版）

微调 LLM agent 团队时，不同训练信号分别把**偏好轴**（愿意合作）和**技能轴**（会合作）推动了多少？变化能否迁移到未见队友？

贡献按重要性排序：
1. **主贡献：溢出。** 只在零成本协作（c=0）上训练，是否改变有成本时（c>0）的帮助行为和被剥削程度？核心对比是 RL-Team-c0 vs RL-Own-c0。
2. **框架：** 同一环境、同一套测量下，受控比较几种训练信号对两个轴的效应量。
3. **支撑分析：** 两个轴的变化向未见队友、未见成本、未见任务包装（skin）的迁移比例。

已有工作（不要当成我们的发现）：
- 自身收益 RL 会变自私、团队收益 RL 会被剥削（2511.19405、2410.01639）；
- "不会 / 不愿"的自动化分解（2604.07821，只有评估，没有训练）。

详见 `coop/v2/NOVELTY_LOG.md`。

## 2. 为什么不沿用旧路线（背景，1 分钟读完）

旧项目在 Collab-Overcooked 上做了 12 天，没有产出核心结果，原因有四：
- 共同收益环境里 W 无法定义；
- 4B 模型处于执行地板；
- 两种奖励只差缩放；
- 每端点只有 8 局。

旧代码、数据、结果**全部保留，不要修改**，也不要启动旧作业。旧协议的哈希冻结体系不要沿用。

## 3. 设计要点（细节见计划 §2–§5）

- **环境 SplitOrder**：
  - 双人订单任务，每人最多 8 步，每步输出一个 JSON 动作；
  - 私有库存和订单，只能通过 `say` 沟通；
  - 状态提示中**直接列出每个动作带来的双方分数变化**。
- **变体**：

| 变体 | 测什么 |
|---|---|
| Solo | A |
| Coop-Full | 综合结果 |
| Coop-AutoFulfill（系统替本方给出） | S |
| Coop-AutoRequest（系统替本方请求） | W0 |
| Help-c | Wc |
| Recip-c | R |

  每个 Coop 实例由一个 Solo 实例派生，两者可以配对比较。
- **偏好指标的有效性条件**（每个端点都要过）：
  - 操纵检查："只顾自己"时 c>0 的帮助率 ≤10%；"顾双方总分"时 b>c 的帮助率 ≥90%；读收益变化正确率 ≥90%；
  - 措辞 / 选项顺序翻转率 ≤20%；
  - 可解析率 ≥95%。

  不过的端点，偏好指标记为"不可估"，不删除，也不把无效回答算作自私。
- **条件**：Base、SFT，加 2×2 RL（训练任务 c=0 / c>0 × 奖励 自身 / 团队），3 个训练种子，RL 都从同种子的 SFT 出发。
- **队友**：
  - 训练用群体：脚本 cooperative / lazy / noisy / TFT，加 1 个冻结的开源 LLM；
  - 未见队友：脚本 selfish / verbose / forgetful、3 个 API 模型、1 个没用过的开源模型。
  - 未见队友在 Phase 4 冻结，此前**只能用于资格检查**，不能用于调参。

## 4. 你现在要做的：Phase 1（10/1–10/5，只需 CPU）

目录 `coop/v2/`，按计划 §6 Phase 1 建立：
- `splitorder/`：`env.py`、`instances.py`、`render.py`、`parse.py`、`modes.py`、`scripted.py`、`tests/`
- `partners/`：`registry.json`、`api_partner.py`、`local_partner.py`
- `eval/`：`run_eval.py`、`metrics.py`、`manip_check.py`

具体要求：
1. `instances.py` 用种子生成 Solo 实例，再派生 Coop 实例；用 BFS 验证：Solo 能独立完成，Coop 单人完成不了、双方 oracle 能完成。
   参数：c ∈ {0,1,2,3,4,6,8,10,12}，b ∈ {6,10}；skin 为 kitchen、lab、warehouse。
2. `parse.py` 宽松解析 JSON；解析失败记为无效动作（按 wait 执行并罚 0.5 分），**不做静默修复**。
3. `run_eval.py` 逐局输出 JSONL，每步记录：prompt、原始输出、解析结果、动作、双方分数变化，以及实例 / 变体 / c / b / 角色 / 队友。
4. `metrics.py` 按计划 §2.1 计算 A、S、W0、Wc（AUC、斜率、c*）、R，并输出按实例配对的表。
5. 检查 GPU5 能否访问 API。API key 向用户要，**不要写进代码或提交**。

**门槛 G1（10/5）**：
- 单元测试全过：oracle×oracle 在各变体上达到理论值；单个 oracle 在 Coop 上完成率为 0%；收益账本逐项断言；同种子可复现。
- 随机策略、oracle、两个 API 模型把全部变体跑通。

**交付**：`coop/v2/reports/G1.md`（一页：做了什么、测试结果、数字、偏离计划之处、下一步），然后通知用户，由 Claude 审阅。

## 5. 后续阶段与门槛（不要提前跑）

| 阶段 | 时间 | 内容 | 门槛 |
|---|---|---|---|
| Phase 2 | 10/6–10/8 | Qwen3-4B（revision `1cfa9a7`）、Qwen3-8B，关闭 thinking，加 API 参照，做 Base 测量 | G2：A 在 20–85%；S 缺口 ≥15pp；有效性条件；默认帮助率在 15–85%。4B 和 8B 都过不了有效性条件 → 停下找用户 |
| Phase 3 | 10/9–10/13 | SFT（复用 `continuation_scripts/train_sft_lora_v2.py`，只用 c=0 数据）；批量 GRPO（`coop/v2/train/grpo.py`，vLLM rollout + peft 训练）；奖励信息审计；性能剖析 | G3：≥30% 的组方差非零，≥15% 的组里自身 / 团队奖励排序不一致 |
| Phase 4 | 10/14–10/20 | 种子 0 跑四条 RL 臂；只看训练奖励和格式来选迭代数与 lr（最多调两次）；然后冻结 `PROTOCOL_FINAL.json` | G4：奖励上升，格式有效率 ≥95% |
| Phase 5 | 10/21–11/3 | 正式训练：3 种子 × 4 臂 + SFT；16 个端点全量评估（计划 §5） | — |

## 6. 规则

- 每道关交一页报告到 `coop/v2/reports/`，进度记在 `coop/v2/TRACKER.md`。只维护这两份，不要另建新版本号的计划文件。
- 冻结只在 Phase 4 做一次。**不能**根据偏好指标的方向去调提示、超参或挑检查点。
- 脚本跑完 ≠ 结果；CPU 测试通过 ≠ GPU 训练通过。报告里写实际数字，失败和零结果照实写。
- 偏离计划（改门槛、改参数网格、跳过步骤）必须写进报告，并事先告知用户。

## 7. 机器与环境

- 代码在本机 `/home/dev/Agent/Multi-RL/coop/v2/`（dev@10.144.77.1）。这台机器**没有 NVIDIA GPU**，Phase 1 在这里完成。
- GPU 在 GPU5（`ssh gpu5`，2×4090 24GB，多人共用）。GPU 作业必须通过 `continuation_scripts/gpu5_with_occupiers.py` 启动，结束后确认 GPU0/1 的 occupy.py 已恢复（约 21,829 MiB）。
- 本机没有装 Python 环境，模型权重也没有拷过来。恢复信息见 `../handoff_metadata/ENVIRONMENT.md`、`model_inventory.json`。
  Qwen3-4B 必须用原 revision `1cfa9a7208912126459214e8b04321603b3df60c`，不要换成 Instruct-2507 当同一基线。
- 可以复用的旧资产：`train_sft_lora_v2.py`、`rl_action_core.py` 的回放 / 重载合同与测试写法、`audit_reward_information.py` 的思路。
