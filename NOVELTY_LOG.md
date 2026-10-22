# Phase 0 查新记录（2026-09-30）

对象：`refine-logs/PLAN_V2_20260930.md` §1 的 RQ1–RQ3 和对照问题。
结论只写"在下述检索范围内未找到"，不写"没人做过"。原始查询与输出在 `novelty_raw/`。

## 1. 检索范围

| 途径 | 内容 |
|---|---|
| arXiv API（`novelty_raw/q.py`） | 4 批共 60 组摘要检索（g1–g4.txt）：{cooperation, prosocial, altruism, costly help, social preferences, willingness, disposition, propensity, exploitability, free-riding, over-cooperative, withhold} × {RL, fine-tuning, GRPO, self-play, team/shared reward} × {language model, LLM, LLMs}；另加 zero-shot coordination、ad hoc teamwork、unseen partners、Overcooked、Hanabi 等 |
| WebSearch | 9 次（综述 2 次；训练对合作影响、能力 vs 意愿、共同收益训练→混合动机、零成本协作、跨游戏迁移等 7 次 extended/standard） |
| 前向引用（Semantic Scholar） | 9 篇种子：2604.07821、2511.19405、2410.01639、2604.18596、2502.20073（Collab-Overcooked）、2406.18872、2502.17720、2502.18439（MAPoRL）、2310.03903（LLM-Coordination） |
| 读正文 | 用 WebFetch 读 HTML 全文：2604.07821、2511.19405、2410.01639、2510.15414、2502.18439、2601.15047（综述的开放问题）。**注意：WebFetch 返回的是小模型摘要**，关键结论写进论文前需人工再读原文 |
| 只读摘要 | 其余约 45 篇（见 §3） |

**未覆盖**：
- Semantic Scholar 引用有滞后，近两三周的新论文可能漏掉。
- ICLR 2027 投稿期刚过，OpenReview 上未挂 arXiv 的同期投稿没有查。
- 协作 MARL 路线里只核对了 MAPoRL、MARSHAL 的正文；MAGRPO（2508.04652）、CoMAS（2510.08529）、Stronger-MAS（2510.11062）、CORY（2410.06101）只看了摘要，没确认它们是否附带社会困境评估。
- 综述只从 2601.15047 摘了开放问题，而且与本题关系不大；2512.08743、2502.09053、2412.03920 只读了摘要。
- 没有检索中文文献。

## 2. 逐问题判断

### 对照问题：团队收益 RL 学到的是"权衡"还是"一律给"？——**已有人做过**
- **2511.19405 Learning Robust Social Strategies with LLMs（2025-11）**：多智能体 GRPO，用自身收益训练会收敛到贪婪、剥削策略；用双方收益和训练，得到的合作者"与自己配对时收益最大，但遇到背叛者就容易被剥削"。游戏为 IPD、Split No-Comm、Trust-and-Split，模型为 Qwen/Llama/Gemma。**没有**评估未见游戏、未见队友或未见收益，也**没有**区分能力与意愿。
- **2410.01639 Moral Alignment for LLM Agents（2024-10）**：Gemma2-2b 在 IPD 上用道义/功利内在奖励做 RL，并迁移到 Stag Hunt、Chicken 等 4 个矩阵博弈。功利（团队和）奖励训练出的智能体"不管对手上一步和收益结构，基本总是合作"。
- 相关：2605.30854 SEPO 指出 SFT 会带来过度合作，并用 GRPO 惩罚可被剥削度；2507.20796 用 SFT 注入不同的经济偏好。

→ 我们的 RL-TeamCost 臂在这些工作面前只能算**复现/对照**，不能当主贡献。

### RQ1 的测量部分：分开"能力失败"和"合作失败"——**评估层面已有人做过，训练层面未找到**
- **2604.07821 More Capable, Less Cooperative?（ICML 2026）**：10 个智能体，信息共享**零成本**。用 Auto-Request / Auto-Fulfill（自动完成沟通的一侧）做因果分解，区分能力失败与合作失败。发现 o3 只拿到最优集体收益的 17%，o3-mini 拿到 50%，而且"强模型在没有任何好处的情况下也会扣住信息"。干预只有提示和小额激励，**完全没有训练**；未来工作写的是更丰富的环境、更长回合、竞争性激励。
- 只报 Solo vs 协作差距（相当于 A vs C）、同样只做评估的：2511.02687 Collaboration Gap、2608.22152 Collaboration Tax、2601.13295 CooperBench。
- 跨模型的"合作倾向 ≠ 能力"：2604.18596（25 个模型，并称合作倾向"由训练管线塑造"，但属于观察性研究）、2604.20658。

→ "能力/协调/意愿"的分解本身不新。**在本检索范围内未找到**：用同一分解去比较**受控训练信号**（SFT、自身收益 RL、团队收益 RL）效果的工作。

### RQ2：只在无成本合作任务上训练，是否改变有成本时的帮助与被剥削度？——**本检索范围内未找到直接做过的**
- 协作 MARL 训练 LLM 的工作只报任务表现：MAPoRL 的正文没有任何社会行为或被剥削度评估，只在风险声明里推测了一句；MARSHAL 在 Hanabi 等合作/竞争游戏上训练，只报游戏收益和推理基准。MAGRPO、CoMAS 等只看了摘要（见未覆盖）。
- 最接近的是**观察性**证据："推理训练后的模型更不合作"（2502.17720、2506.23276、2604.15267），但也有相反结论（2602.07777：推理模型更符合激励，聊天模型过度合作）。这些都不是受控训练实验。
- 2406.18872 在 Deal or No Deal 里把目标从完全合作调到完全竞争，分别做自博弈微调，但没有测跨目标的迁移，也没有测有成本的帮助。

→ 这是目前最可辩护的主贡献，前提是补查 §1 未覆盖的部分。

### RQ3：迁移到未见队友——**问题本身已有人研究，只能作为评估维度**
- 2608.12253 Simulator Collapse：只对着一个冻结 LLM 队友做 RL，会过拟合到它的主模式，对未见模拟器和真人迁移差；用队友群体共训可以缓解。
- 2602.21515 用策略风险厌恶训练，提升对未见队友的协作；2602.16301 表明面对多样的共玩者训练会自然诱导合作。
- 2609.05279 研究换队友带来的沟通代价（评估）。

→ 未见队友迁移要做，但写成评估维度，不写成创新点；训练队友必须是群体，不能是单一队友。

## 3. 必须引用的清单（按与本题的接近程度）

1. 2511.19405 Learning Robust Social Strategies with LLMs
2. 2604.07821 More Capable, Less Cooperative? (ICML 2026)
3. 2410.01639 Moral Alignment for LLM Agents
4. 2605.30854 SEPO（SFT 带来过度合作、可被剥削度惩罚）
5. 2608.12253 One Frozen Simulator Is Not Enough
6. 2502.20073 Collab-Overcooked；2511.02687 Collaboration Gap；2608.22152 Collaboration Tax；2601.13295 CooperBench
7. 2604.18596、2604.20658（合作倾向 ≠ 能力，跨模型）
8. 2502.17720、2506.23276、2604.15267、2602.07777（推理与合作的相反发现）
9. 2502.18439 MAPoRL、2508.04652 MAGRPO、2510.15414 MARSHAL、2506.24119 SPIRAL（协作/博弈 RL 训练路线）
10. 2406.18872 Deal or No Deal 自博弈；2608.13787 SocialRL（助手型倾向让代理人让步、跨领域迁移随博弈结构变化）
11. 2510.08255 ShapeLLM、2602.21515、2602.16301、2609.05279
12. 2605.27586 You Only Align Once、2608.23969（迁移相关，Phase 0.5 补入）

## 3.5 Phase 0.5 补查（2026-09-30 晚）

原文存放在 `novelty_raw/fulltext/`（PDF 与 pdftotext 文本）。这一轮由我直接读文本，不经 WebFetch 摘要。

**(a) 协作 MARL 训练路线的正文核对**：MAGRPO（2508.04652）、CoMAS（2510.08529，ICLR 2026）、Stronger-MAS（2510.11062）、CORY（2410.06101）。
全文检索 prisoner / social dilemma / exploit* / altruis* / selfish / free-rid* / defect* / prosocial / public goods / mixed-motive / partner，
四篇均**没有**社会困境、有成本帮助或被剥削度评估。唯一的命中是 CoMAS 里的"defect"（指代码缺陷）和"exploit the reward signal"（指奖励作弊），与本题无关。
任务域：MAGRPO 为写作与编程；CoMAS 为数学与编程；Stronger-MAS 为编程、数学、规划、游戏；CORY 为 IMDB 与 GSM8K。
→ RQ2 的缺口成立：做"完全合作训练"的这批工作没有测对社会行为的副作用。

**(b) 三篇最接近论文的原文核对**
- 2511.19405：
  - 团队收益（sum-of-rewards）基线的结论只出现在 Trust-and-Split 一个环境中（原文 Fig. 4，8 个种子），原话是"cooperators … when paired with defectors, they are easily exploited"；
  - 基座为 Qwen2.5-7B、Qwen3-8B、Llama-3.1-8B、Gemma-3-4b；
  - 相关工作一节明确写道，MAPoRL 等"focus on fully cooperative settings and do not involve incentives to defect, exploit"——**作者自己也没有测完全合作训练的溢出**，可在我们的引言中引用这一句；
  - 未来工作：更好的优势估计、更复杂的环境、多于两个智能体。
- 2604.07821：
  - Auto-Request 让系统替智能体发请求，智能体只决定是否履行，原文称"isolates cooperation on the sending dimension"；Auto-Fulfill 让系统替智能体履行，智能体只决定请求什么、何时提交；另设 Perfect-Play 作为上限；
  - 8 个 API 模型；干预只有指令协议、小额发送奖励、隐藏收益榜，**没有训练**；
  - 讨论部分写的未来工作是把分解推广到更丰富的环境和更长回合。
  - 我们沿用这套分解时要注明出处；我们的差异在于用它比较训练信号，并加入有成本条件。
- 2410.01639：
  - Gemma2-2b-it，只在 IPD 上训练，迁移到 4 个矩阵博弈；
  - 原文写功利（团队和）奖励模型"essentially always chooses to cooperate, regardless of its opponent's last move or the game's payoff structure"，并解释为 IPD 中互相合作本来就是最优，所以学到了偏向合作的策略；
  - 没有协调技能维度，也没有 LLM 未见队友（测试对手是 Random、AD、AC）。

**(c) OpenReview / ICLR 2027**：OpenReview API 的投稿列表接口要求人机验证（403 ChallengeRequired），全文搜索接口返回 0 条，可能是投稿尚未公开。
网页搜索 site 级查询也没发现相关同期投稿。**此项实质上未能完成**，建议 10 月中旬 ICLR 投稿公开后再查一次。

**(d) 补充网页检索**（5 次）：后训练阶段（base vs RLHF）对经济博弈行为的影响；合作游戏 RL 训练后向 IPD/公共品的跨游戏迁移；
训练信号与合作技能/意愿分解。只找到观察性结论，例如"RLHF 可能使模型在独裁者博弈中更利他""RLHF 效应方向因厂商而异"，未找到受控训练实验。
arXiv 第 5 批检索（base/RLHF/post-training × 利他/经济博弈）见下方 (e)。

**(e) 第 5 批检索**：arXiv API 先限流（429），后来持续超时，改用 arxiv.org 网页版高级搜索（`novelty_raw/web_q.py`、`g5_web.out`）。共 10 组，其中 6 组只命中 0–1 条且都不相关。新发现两篇与贡献③（迁移）相关的工作，需补进引用：
- **2605.27586 You Only Align Once（2026-05）**：把教师模型的合作推理蒸馏进 Qwen3-14B，只在团队版 IPD（Red-Black Game）上训练，零样本迁移到 Sugarscape 交易也有效。
  它训练的是**混合动机**博弈，测的是跨环境迁移和对未训练队友的影响，不涉及零成本协作训练的溢出，也不分技能/偏好两个轴。
- **2608.23969 Investigating Knowledge Transfer Across Interactive Dialogue Games（2026-08）**：在 clembench 对话游戏上微调，测游戏之间的迁移，只看任务表现，没有社会偏好维度。

其余命中（2510.08872 GTAlign 用社会福利奖励对齐助手；2512.07462、2606.30454 为评估研究）与本题只是远相关。
→ 三条贡献的判断不变；③的相关工作里补上 2605.27586 和 2608.23969，写清差异：它们只迁移"训练过的合作行为"或"任务技能"，我们分轴比较偏好与技能的迁移比例。

## 4. 对 PLAN_V2 的修改建议（用户已于 2026-09-30 确认，已并入 PLAN_V2.1）

1. **主贡献收窄为 RQ2 + 训练层面的分解**："协作训练（c=0）对有成本帮助和被剥削度的溢出"，并用 2604.07821 式的自动化分解区分每个训练信号改变的是能力、零成本合作意愿，还是有成本帮助。
2. **环境增加分解条件**：Coop 变体加 Auto-Request（系统替你请求，只测你愿不愿给）和 Auto-Fulfill（系统替你给，只测你会不会请求/完成）。原因是 2604.07821 发现即使零成本也有扣信息现象，c=0 下的 C 里混着意愿成分，不分开的话 A/C/W 仍会混在一起。
3. **RL-TeamCost 降级为复现对照**，预期写明"按 2511.19405 / 2410.01639，应出现一律给、被剥削"；我们只补它们缺的未见成本/队友/表面形式评估，不作卖点。
4. **训练队友用群体**（脚本多风格，最好再加 1–2 个冻结 LLM），依据 2608.12253。
5. 投稿前补查：MAGRPO、CoMAS、Stronger-MAS、CORY 的正文，以及 OpenReview 上 ICLR 2027 的同期投稿。
