# 第二模型家族：HF 访问核验与 P1 准备（2026-10-22）

**状态：准备完成，模型访问仍阻塞；未运行 Llama/Gemma P0，未启动 P1–P3。**

已从用户指定的 `.secrets/huggingface_key` 在进程内读取 token。HF 身份认证成功，token 为 fine-grained，且允许读取获准访问的 gated 仓库。当前问题不是缺少 token，也不是关闭了 gated-read 权限。

| 模型 | 已认证的 config / 首个权重分片请求 | HF 服务端原因 |
|---|---|---|
| meta-llama/Llama-3.1-8B-Instruct | 均为 403 GatedRepoError | “Your request to access model meta-llama/Llama-3.1-8B-Instruct has been rejected by the repo's authors.” |
| google/gemma-2-9b-it | 均为 403 GatedRepoError | “Access to model google/gemma-2-9b-it is restricted and you are not in the authorized list.” |

这与此前无 token 时的 401 不同。公开仓库元数据可见不等于配置或权重可下载。未调用完整下载命令，以免将访问失败误记为下载完成。没有将 token 写入新文件、命令行参数、日志或 HF 登录缓存。

## 已准备的内容

- 执行仓库已合并最新 `main`：`e97048de064ae16550583a6f7dbed8de67bfbf50`；保留原有七个本地适配文件，完整补丁随本报告保存。没有改动训练合同、阈值或既有失败判定。
- 已生成两个 Llama P0 作业和完整 P1 待执行作业清单。28 条作业命令只做了 shell 语法及依赖核对，**没有提交队列或执行**。初始训练是计划 §2.3 的 11 个 run：own_c0/team_c0/own_recip 各 seed 10/11/12，masked 为 seed 10/11；后续续训仍由原登记正对照决定。
- 待执行 P0 保持原 `c0 cost` σ 审计、`LHRSWDK` 开发面板、Base/Base_b 和原采样合同。没有生成虚构 σ 或准入结果；格式 ≥95%、K 条件差 ≥15pp 且区间下界 >0 的规则保持不变。
- 本机 vLLM 0.8.5 的 `LlamaForCausalLM`、`Gemma2ForCausalLM` 均声明 `SupportsLoRA`。这只是静态支持确认，实际加载、停止符、logprob、LoRA 和同卡显存仍待相应模型 P0 验证；没有升级依赖。
- stopclock 当前分配为 GPU 0–3。本次没有占卡、启动服务或预留 GPU。未来优先考虑 4/5，但启动前必须重新核对共享用卡和所有预留文件；不可直接运行默认占全部 8 卡的完整队列。
- 原 3 对 3 诊断不再训练或评估；H100 Qwen 三个 seed 的同环境参照保留在 `reports/h100/anchor_3v3_diagnostic_20261022/READOUT.md`。Mistral 原格式失败仍保留，OLMo-2 不兼容结论不变。

## 下一步

1. 用户可用已获 Llama 许可的账号对应的 Read token 更新原秘密文件；当前账号的 Llama 请求是被拒绝，而非待审核。
2. 或在 https://huggingface.co/google/gemma-2-9b-it 申请并获得访问许可，再确认当前 token 的仓库范围覆盖该模型。此为计划内备选的访问准备，不自动变更当前 Llama 作业清单。
3. 获得实际文件访问后，下载时记录不可变 revision，核对完整分片/索引及哈希；仅执行第二家族 P0 σ 审计和原同批开发准入。Gemma 启用时需明确记录备选原因及其准入结果。
4. 汇报 P0 后由用户决定是否放行 P1–P3；目前清单全部保持未执行。不会补跑旧锚点或使用封存集诊断下载问题。

HTTP 证据见 `hf_access.json`；环境版本、静态兼容性、资源快照、源码哈希、未执行作业清单和原有适配补丁随报告保存。秘密扫描及校验和见 `SECRET_SCAN.json`、`SHA256SUMS`。
