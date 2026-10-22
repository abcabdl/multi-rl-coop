# Gemma eager 注意力适配与训练冒烟

**两轮全部通过；P1 已按用户授权自动启动，P2/P3 未启动。此为冒烟报告，P1 结果尚未完成。**

仅对配置带 attn_logit_softcapping 的模型加载 attn_implementation="eager"；Qwen 保持原默认路径。完整修改见 local_adaptations.patch。

CPU 数值核对：Gemma trainer 与 eager 的最大 logprob 误差为 0；旧 SDPA 路径差约 0.15861。Qwen 的默认 SDPA 与数值保持一致。

GPU 4，Gemma-2-9B-it 固定 revision 11c9b309abf73637e4b6f9a3fa1e92e615547819，own_c0 seed99，两轮，σ=3.23，原训练和采样合同；只改变必要的注意力实现。

| iteration | sampler gap | TIS mean | format | trainer peak GiB |
|---|---:|---:|---:|---:|
| 1 | 0.013147 | 0.999949 | 99.70% | 21.95 |
| 2 | 0.013790 | 0.999644 | 98.88% | 21.95 |

三次 adapter 热加载成功，无 OOM。gap≤0.02、每轮格式率≥0.95；TIS 的“约1”在启动前操作化为 [0.95,1.05]，这是冒烟健康检查，不是注册假设阈值。

P1 只使用 GPU 4–7；stopclock 使用 0–3。11 个初始 run，后续正对照及一次 it40 续训（若触发）沿用登记规则；H3 不可检验，masked 只描述。最终报告将同时列每个 H 端点的帮助率和未知率，以及同一封存面板上的 H100 Qwen s10–s12 描述参照。

本包不含模型、adapter、优化器状态或 rollout。原始冒烟输出全部保留在 /data/fd/zhangrunzhe/h100_results/gemma9b/runs/smoke_own_c0_s99。
