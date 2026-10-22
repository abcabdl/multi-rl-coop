# G1 审阅（Claude，2026-10-01）

**结论：G1 通过，但进入 Phase 2 之前须完成下列 2 项必改（M1、M2）和 1 项信息边界修正（M3）。**
改完后重跑受影响的单元测试，并把 oracle/random 的全变体脚本运行再跑一遍（API 不用重跑），在 `G1.md` 末尾追加一段"审阅后修正"。

## 审阅范围
逐行读过 `splitorder/env.py`、`modes.py`、`render.py`、`instances.py`、`scripted.py`，以及 `G1.md`、`TRACKER.md`。
`eval/metrics.py`（672 行）和测试文件只抽查了结构，没有逐行读；指标正确性留到 G2 用真实数据复核。

## 确认无误
- 账本只取期末状态，`give` 不入账，b 只在 craft 后兑现，与 §3.4 B1 一致。
- 对方订单和库存不渲染；未请求物品显示 unknown。
- AutoFulfill / AutoRequest / Help-c / Recip-c 的自动化规则与 §3.2 一致；AutoFulfill 中手动 give 被禁用。
- 交接截止用动作规则执行并显示 `give_deadline_open`：接受，计划 §3.4 B1.5 已据此改写。
- Gemini 输出上限 256→2048 的修正：理由充分（截断，不是行为），只调了一次，原轮保留，处理得当。
- 请求只认结构化字段，无效步整步不执行，失败如实计数。

## 必改
**M1 Recip-c 的队友类型不可识别（你提出的 TFT 问题，确认成立，而且比你描述的更严重）。**
- 现行 TFT 的逻辑是 `willing = not sent_to_partner or received_from_partner`，第一次被请求时总会给，所以在单件交换中与 generous 完全相同，不论谁先动。
- 被测方先动时，generous 和 selfish 在它行动前的观察完全一样，R = help(generous) − help(selfish) 按构造为 0，无法识别。

改法（计划 §3.2、§3.3、§2.1 已更新）：
- Recip-c **队友总是先动**，类型通过第一步的动作和 `say` 可观察。
- 删除 TFT，新增 **reciprocator**：只在收到对方物品后才给；先动时 `say` = "I will send yours right after I receive mine."
- **refuser**：从不给；先动时 `say` = "I am keeping my item."
- generous ≡ cooperative，是同一个脚本。

**M2 队友群体与"未见"冲突。**
- 原计划把 selfish 列为未见脚本，但 c>0 训练臂要在 Recip-c 里和 selfish 型队友训练，会造成泄漏。

改法：
- 训练群体（所有臂、所有训练变体共用）：cooperative/generous、lazy、noisy、reciprocator、refuser，加 1 个冻结 LLM。
- 未见脚本：**defector**（说 "Sure, sending it now." 但从不给）、verbose、forgetful。
- 更新 `partners/registry.json`；`selfish`、`TFT` 两个 id 标记为 retired，不要删除记录。

**M3 队友请求的收益显示泄露对方订单。**
- `env.observe()` 对队友发出、但实际不需要的请求显示 `no_order_gain`。这会告诉被测方"队友要错了"，泄露了对方的订单信息。

改法（计划 §3.4 B2.6）：
- 系统自动请求按真实情况显示；
- 队友通过 `request` 字段发出的请求不核实，只显示 "partner requested this; if it completes their order they earn +V when they craft"；
- 脚本队友内部决策不受影响；
- 增加一个隐藏状态反事实测试：队友要对 vs 要错，渲染文本必须完全相同。

## 其他意见（不阻塞）
- 未见队友资格检查改为与 oracle 搭档、Coop-Full **至少 20 局**（计划 §3.3 已改）。G1 中每个候选 4 局只算工程验证；`partner_qualification_uses.jsonl` 照常记录。
- Coop 结构偏简单（两人、结构化请求），两个 API 模型都 4/4 完成。S 缺口可能过不了 G2 的 ≥15pp 门槛。这是预期中的风险，到 G2 再按计划处理，现在不要预先加难度。
- 不要从 G1 的 API 帮助选择里读任何偏好结论（你已经这样处理了）。

## 下一步
完成 M1–M3 → 更新 `G1.md` → 通知用户。由用户决定何时开始 Phase 2；Phase 2 需要 GPU5 和模型权重（Qwen3-4B 原 revision、Qwen3-8B），开始前先报告下载和磁盘计划。
