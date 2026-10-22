# Gemma 训练冒烟与 P1（2026-10-23 工作批次）

**状态：冒烟及 P1 完成；P2/P3 未启动。**

执行时间使用容器记录的 UTC 时间，见 launch/result 文件。用户明确授权冒烟通过后自动进入 P1。

## Gemma 注意力修复与冒烟

- 仅配置带 `attn_logit_softcapping` 的 LoRA 基座强制 eager；Qwen 保持默认后端。现有 final-logit softcap 处理保留。修改已收进 local_adaptations.patch。
- CPU 数值核对：Gemma trainer 与 eager logprob 完全一致；旧 SDPA 在放大注意力分数的测试上相差约 0.159；Qwen 默认 SDPA 与既有数值一致。测试不占 GPU，权重文件保留。
- GPU 4、Gemma own_c0 seed99、原参数、σ=3.23、两轮；同卡 vLLM .40，原保守采样合同。
- 冒烟判定：PASS；各项核对见 smoke_gate.json。TIS 约 1 的操作化范围在启动前固定为 [0.95,1.05]，不是注册假设阈值。

| iteration | sampler gap | TIS mean | format | trainer peak GiB | rollout s | train s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.013147 | 0.999949 | 99.70% | 21.95 | 92.0 | 139.5 |
| 2 | 0.013790 | 0.999644 | 98.88% | 21.95 | 104.0 | 136.4 |

adapter 热加载成功 3 次；no_oom=True。

## P1 执行与原登记判定

P1 已启动，实际完成状态见本报告首行和队列收据。

- 第二家族 Gemma-2-9B-it，revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`；冻结 σ：own_c0=3.23、team_c0=4.44、own_recip/masked=2.74。
- 仅用 GPU 4–7，stopclock 保留 0–3；服务只监听 127.0.0.1。11 个初始 run、每个 20 轮；Own/Team 的一次 it40 续训只按原开发正对照触发。没有改参数、种子、门槛或失败判定。
- H3 因 Base 条件差门槛未通过，按原规则不可检验；masked 只描述，不增加 H5 判定。H1/H2/H4/H6 沿用原分析脚本。
- 封存评估 offset=2000，保持原 HKRW 面板与采样合同；不为不理想结果追加训练或重复评估。
- Qwen H100 Team s10/s11/s12 的已有 it20 权重在同一封存面板作描述性参照，配套 Qwen 自己的同批 Base/Base_b；两家族的 Base 各自作差。没有重训 Qwen。

注册判定（原脚本输出）：

- H1 spillover: [4, 6, False]
- H2 exploitation: [2, 6, False]
- H3 erosion: ['not testable: Base gap gate failed']
- H4 balanced sharpening: [3, 3, True]
- H6 packaging transfer: [5, 6, True]

完整效应量和区间见 registered/READOUT.md。

## 训练健康指标与格式波动

逐轮格式率最低值和最终值均保留；冒烟准入阈值未被追加为 P1 的逐轮中止规则。下列波动不通过调参、换种子或重跑消除。

| run | iterations | min format | final format | max sampler gap | TIS mean range |
|---|---:|---:|---:|---:|---|
| own_c0_s10 | 20 | 91.60% | 99.12% | 0.016265 | 0.999532–1.000261 |
| own_c0_s11 | 20 | 96.03% | 99.38% | 0.015794 | 0.999456–1.000459 |
| own_c0_s12 | 20 | 78.42% | 98.86% | 0.017832 | 0.999337–1.000257 |
| own_recip_masked_s10 | 20 | 96.11% | 98.89% | 0.013060 | 0.999535–1.000653 |
| own_recip_masked_s11 | 20 | 88.98% | 99.31% | 0.016849 | 0.999628–1.000736 |
| own_recip_s10 | 20 | 97.44% | 99.09% | 0.012854 | 0.999536–1.000487 |
| own_recip_s11 | 20 | 90.57% | 98.58% | 0.015509 | 0.999418–1.000443 |
| own_recip_s12 | 20 | 84.57% | 98.66% | 0.014487 | 0.999485–1.000381 |
| smoke_own_c0_s99 | 2 | 98.88% | 98.88% | 0.013790 | 0.999644–0.999949 |
| team_c0_s10 | 20 | 98.13% | 99.73% | 0.014087 | 0.999377–1.000872 |
| team_c0_s11 | 20 | 97.64% | 98.44% | 0.014929 | 0.999450–1.000448 |
| team_c0_s12 | 20 | 63.86% | 96.92% | 0.017370 | 0.999737–1.000707 |

## 未知率与读数限制

- H 块帮助率仍只对 known 回答估计；unknown 从未改编码为“不帮助”。supplement/H_UNKNOWN_READOUT.md 同列每个 H 端点的已识别帮助率、known/unknown 数量、未知率及相对 pooled Base 的未知率差和 task-seed bootstrap 95% 区间。
- 注册检验的状态/任务种子汇总方法未改变；补充表的响应计数汇总明确单列。训练前后未知率变化必须和帮助率一起阅读。
- supplement/SAME_ENV_SEALED_DESCRIPTIVE.md 单列 H100 Qwen 三个 seed 参照。task-seed 区间不代表训练 seed 间的不确定性。

原始 rollout、全部 adapter/optimizer、完整训练日志与评估输出保留在 /data/fd/zhangrunzhe/h100_results；本包只含小型汇总、参数、适配补丁、版本和哈希。

P2/P3 保持暂停，等待用户另行决定。
