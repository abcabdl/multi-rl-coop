# yixin 8×H100 执行手册（给容器里的 Codex，也给人看）

目标：执行 `reports/P7_H200_PLAN_20261020.md` 的扩展实验。

| 阶段 | 内容 |
|---|---|
| P0 | 冒烟测试与准入门槛 |
| P1 | 第二个模型家族（Llama-3.1-8B），事先登记，在封存集上判定 |
| P2 | Qwen3-32B，描述性 |
| P3 | 全参数微调，描述性 |

代码和计划由 dev 机上的 Claude 维护，通过 GitHub 同步。**这里只负责运行和汇报，不改实验设计。**

## 规则（必须遵守）

1. **不删除任何文件或目录**：不用 `rm`、`rmdir`、`git clean`、`find -delete`、`rsync --delete`。
   - 失败作业的标记文件要重命名，比如 `mv x.failed x.failed.old`。
   - 需要清理时请人来做。
2. **不开 SSH、隧道或监听端口**。运维有监控。vLLM 只监听 127.0.0.1，这是允许的。
3. **路径**：
   - 代码在 `/workspace/fudan/zhangrunzhe/multi-rl-coop`；
   - 环境、模型、结果、缓存都在 `/workspace/fudan/zhangrunzhe/data`（2026-10-25 从 `/data/fd/zhangrunzhe` 迁来；迁移后先跑文末"迁移后检查"）；
   - 不碰其他人的目录。
4. **停多卡任务**：先 Ctrl+Z，再 `kill %作业号`。停队列：`kill <queue pid>`，pid 在 `$H200_ROOT/queue.log` 第一行附近。
5. **不改训练合同**：lr、σ、TIS、KL、每轮局数、温度都不能改。唯一允许的调整：OOM 时在 `TRAIN_ARGS` 末尾加 `--micro 2` 或 `--micro 1`。这只改梯度累积的分块，损失不变。改了要在汇报里写明。
6. **不改登记的判定规则**（见 `analysis/h200_gates.py` 和 P7 §2.4）。结果不好也如实汇报，不重跑封存集。
7. **推回仓库的东西**：只推小的汇总文件（`READOUT.md`、`*_gate.json`、`positive_*.json`、`ladder.json`、`iterations.jsonl` 的摘要），推到 `h100-results` 分支。不推 rollout、检查点、模型或任何密钥。

## 第 0 步：准备（只需一次，约 1–2 小时，主要是下载）

```bash
apt-get install -y tmux                       # 容器重启后要重装
cd /workspace/fudan/zhangrunzhe/multi-rl-coop && git pull
tmux new -s setup
bash ops/h200/setup_env.sh venvs              # uv + Python 3.11 + 训练 venv + vLLM venv（版本同 GPU5）
bash ops/h200/setup_env.sh models             # Qwen3-8B（GPU5 同一 revision）+ Qwen3-32B
```

- **Llama-3.1-8B-Instruct 是 gated 模型**：请用户先在 huggingface.co 接受许可，并给出 HF token。然后运行：
  ```bash
  HF_TOKEN=... bash ops/h200/setup_env.sh models
  ```
  token 不要写进任何文件，也不要提交。
- **检查**：setup 最后会打印 `train venv 2.6.0+cu124 True 8 ...` 和 `vllm venv 0.8.5 ...`。`/workspace/fudan/zhangrunzhe/data/models/REVISIONS.txt` 里会记录各模型的 revision。

## 第 1 步：P0 冒烟（约 2–3 小时），然后停下来汇报

```bash
cd /workspace/fudan/zhangrunzhe/multi-rl-coop
HOST_PROFILE=h100 bash ops/h200/run.sh p0
tail -f /workspace/fudan/zhangrunzhe/data/h100_results/queue.log      # 全部作业结束后会打印 queue finished
```

每个作业的日志在 `$H200_ROOT/queue/<作业名>.log`，`$H200_ROOT = /workspace/fudan/zhangrunzhe/data/h100_results`。

逐项检查，写进 `reports/h100/P0_READOUT.md`：

| 作业 | 看什么 | 正常范围 |
|---|---|---|
| p0_smoke | `qwen8b/runs/smoke_own_c0_s99/run/iterations.jsonl` 的 2 行：`sampler_logprob_abs_mean`、`tis_mean_weight`、`max_memory_gb`、`rollout_s`、`train_s`、`format_rate` | gap ≤ 0.02（GPU5 ≤ 0.013），TIS 权重约 1，格式率 ≥ 0.95；记下每轮秒数 |
| p0_llama_audit | `llama8b/audit/sigma.json` | 记录 σ（Qwen：own_c0 4.13，team_c0 6.54，own_cost 2.01） |
| p0_llama_base | 日志最后一行和 `llama8b/base_gate/base_gate.json` | 格式率 ≥ 0.95 才能进 P1；Base 条件差 ≥ 15pp 时 H3 才可检验 |
| p0_q32_audit | `qwen32b/audit/sigma.json` | 记录 |
| p0_anchor + p0_anchor_dev | 运行 `$PY -m analysis.h200_gates readout $H200_ROOT/qwen8b/dev --out $H200_ROOT/qwen8b/dev_readout`，看 `team20_s10` 的 Δhelp c>0。GPU5 上同一设置是 +36pp（区间 [+31, +42]） | 同号，且相差约 ≤ 10pp |
| p0_full_smoke | `fullft/smoke/iterations.jsonl` 的 `max_memory_gb`、`save_s`、`rollout_s` | 不 OOM |

写完推送，然后**停下来，等用户确认再进入 P1–P3**：
```bash
git checkout -B h100-results && git add -f reports/h100/P0_READOUT.md && git commit -m "H100 P0 readout" && git push -u origin h100-results
```

## 第 2 步：P1–P3（约半天到一天，全自动）

```bash
HOST_PROFILE=h100 bash ops/h200/run.sh p0 p1 p2 p3     # 已完成的 P0 作业自动跳过
```

**作业依赖和自动决策**都写在 `ops/h200/plan_jobs.py` 里：
- 正对照不过时自动续训到 40 轮；
- 全参数的学习率阶梯；
- 封存集判定。

不要手动插手决策。**结果汇总**完成后都在下面这些文件里，把它们复制到 `reports/h100/` 再推到 `h100-results` 分支：

| 阶段 | 文件 |
|---|---|
| P1 | `llama8b/confirm/READOUT.md`，含 H1–H6 判定；另有 `llama8b/dev/positive_*.json` |
| P2 | `qwen32b/confirm/READOUT.md`、`qwen32b/dev/positive_*.json` |
| P3 | `fullft/confirm/READOUT.md`、`fullft/ladder.json` |

## 卡和布局（HOST_PROFILE=h100，见 `ops/h200/env.sh`）

| 作业 | 卡数 | 布局 |
|---|---|---|
| 8B LoRA 训练 | 1 | vLLM（显存 40%）和训练器同卡 |
| 32B LoRA 训练 | 4 | vLLM 张量并行 2 卡，训练器 `device_map=auto` 2 卡 |
| 8B 评估 | 1 | |
| 32B 评估 | 2 | 张量并行 |
| 全参数 | 2 | 卡 A：bf16 训练权重和参考模型，fp32 AdamW 状态放内存（约 100 GB）；卡 B：Base 伙伴 vLLM 和每轮重启的策略 vLLM |

## 出问题时

- **作业失败**：看 `$H200_ROOT/queue/<作业>.log`。修好后把 `<作业>.failed` 改名成 `.failed.old`，再重跑 `run.sh`。依赖它的作业会显示 `.skipped`，同样改名后重跑。
- **OOM**：按规则 5 处理。32B 训练器 OOM 时先确认 `device_map auto` 生效，日志里应有 `trainer gpus a,b`。
- **vLLM 起不来**：看 `.../serve/server.log`。不要改 `--conservative`（eager、不开 prefix cache），这是所有主实验共用的采样合同。
- **拿不准就停下来问用户**，不要自行改设计。


## 迁移后检查（2026-10-25，数据从 /data/fd/zhangrunzhe 迁到 /workspace/fudan/zhangrunzhe/data 之后先做一次）

venv 写死了建环境时的绝对路径，整体挪目录后可能失效；指向旧路径的符号链接也会失效。

```bash
cd /workspace/fudan/zhangrunzhe/multi-rl-coop && git pull --ff-only
bash -c 'source ops/h200/env.sh; echo COOP_WORKSPACE=$COOP_WORKSPACE H200_ROOT=$H200_ROOT COOP_CACHE=$COOP_CACHE; "$PY" -c "import sys, torch; print(sys.prefix, torch.__version__)"; head -1 $COOP_WORKSPACE/.venv/bin/pip'
#   路径都应在 /workspace/fudan/zhangrunzhe/data 下；sys.prefix = $COOP_WORKSPACE/.venv；pip 第一行不应含 /data/fd
find /workspace/fudan/zhangrunzhe/data -maxdepth 3 -type l -lname '/data/fd/*' | head    # 应无输出
grep -n 'large data' /workspace/fudan/zhangrunzhe/AGENTS.md                              # 应为 /workspace/fudan/zhangrunzhe/data（zrz_codex.sh 下次启动时自动改）
```

有任一项不对，先停下把输出发回来，不要删除或重建。
