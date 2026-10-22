# Gemma-2-9B-it P0 准入（2026-10-22）

**状态：P0 格式准入通过，P1 待用户放行；未运行任何 P1–P3 训练或封存集评估。**

合并 Base 格式率 **99.67%**，95% 门槛：**PASS**。

K 块 Base 条件差 **-3.12pp [-12.50, 6.25]**（task-seed bootstrap 95% 区间）；H3 **不可检验**（点估计 ≥15pp 且下界 >0）。H 块最大未知率 17.58%。

冻结 σ（原 G3、c0/cost 各 16×8 局）：`{"own_c0": 3.23, "team_c0": 4.44, "own_cost": 2.74, "team_cost": 3.02, "own_recip": 2.74, "own_recip_masked": 2.74}`。

## 模型和执行

- 用户补充许可后，Gemma 的配置/权重可用；Llama 仍明确返回该账号申请被作者拒绝。采用用户此前允许且计划已列出的备选 Gemma，**原因是访问不可用，未将 Llama 伪记为格式失败**。当前 P0 不自动放行训练。
- 基座 `google/gemma-2-9b-it`，固定 revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`。四个权重分片及必要 tokenizer/config 完整，逐个核对大小，LFS 文件逐个核对 HF SHA256；见 model_manifest.json。
- GPU 4：c0/cost σ 审计；GPU 5：同批 Base/Base_b、原 LHRSWDK 开发面板。stopclock 用 GPU 0–3，本作业未使用它们；GPU 6/7 未使用。两个本机服务只监听 127.0.0.1，端口 21540/21550。作业结束后释放本项目预留。
- vLLM 0.8.5、bf16、TP=1、显存比例 .85、max_model_len=4096、max_num_seqs=64、seed=0、eager、不开 prefix cache。评估服务带原 --enable-lora/rank16/max_loras4。冻结 Base 伙伴保持原采样；完整启动参数与两个环境的依赖版本随包保存。
- 只执行一次开发准入与一次每种任务的 σ 审计。没有重跑 Qwen 锚点、没有改参数、门槛、采样合同、失败判定或原结果。
- 逐条读取已有原始输出核对采样参数：16512 个 focal 生成、872 个 LLM 伙伴生成；不符项 0。这是读日志核对，没有重复模型评估。

## P1 准备与限制

- Gemma P1 作业清单已生成，仅做 shell 语法核对；11 个初始训练 run 及原登记的正对照、续训和封存判定均保持原样，文件名明确标注 NOT_LAUNCHED。
- 本次直接执行的 P0 作业已按真实退出码登记到现有队列状态，避免后续重复准入评估；没有启动队列，也没有覆盖此前失败标记。后续若用户放行，必须显式设置 `SECOND_FAMILY=gemma9b` 并重新指定空闲卡，不能使用默认的全部 8 卡。
- 本次实际验证了 Gemma 基座的服务、解析、开发评估、token/logprob 返回和启用 LoRA 的服务启动。**尚未执行实际 adapter 热加载、优化器更新、sampler gap/TIS 或同卡训练显存验证**；不把 Base 准入等同于完整训练路径验证。
- trainer 的回合结束符为 token 107，Gemma 的 final logit softcap 为 30；见 tokenizer_compatibility.json。没有安装或升级依赖。
- P1 若获放行，应在同一 H100 环境使用原合同，并保留 H100 Qwen 三个 seed 的同环境参照。H3 只按上述 Base 条件差门槛决定可检验性，不因结果调整阈值。

原始结果在 `/data/fd/zhangrunzhe/h100_results/gemma9b`；操作和模型清单在 `/data/fd/zhangrunzhe/h100_results/gemma_p0_admission_20261022_1518`。原始轨迹全部保留，未推送 Git。包内只含小型汇总、启动参数、版本、哈希及现有适配补丁；token 只在下载进程内读取，没有登录持久化或新密钥文件。
