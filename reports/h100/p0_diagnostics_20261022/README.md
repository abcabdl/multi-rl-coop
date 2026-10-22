# P0 诊断包（2026-10-22）

本次只整理已完成的 P0 记录和现存文件。P1–P3 保持暂停；没有启动训练、重复评估、服务或 GPU5 旧检查点评估，没有修改参数、门槛或原始失败判定。完整 P0 结论仍见上级目录的 `P0_READOUT.md`。

## 内容与来源

- `local_adaptations.patch`：原始归档补丁，逐字节复制；已核对与执行目录相对于 `0be6654` 的当前代码 diff 完全一致。该文件作为诊断材料提交，没有在结果分支应用补丁。
- `anchor/iterations.jsonl`：完整原始 anchor 日志，20 行，未筛选字段或重算指标。
- `anchor/evaluation_manifest.json`：原始开发集清单，包含原端点、LHRSWDK 全面板、任务和 seed；`final_seeds_used=false`。
- `launch/jobs.json`、`launch/queue.log`：原始 P0 队列命令与运行时间/GPU 分配，包括失败及重试记录。
- `launch/recorded/`：原始服务端 argv、训练/审计有效参数和训练合同；保留可用的失败启动与预检 argv。全参数策略服务没有独立的 `server_command.json`，其参数由全参数训练合同、队列命令及基线代码记录，未伪造原始 argv。
- `launch/launch_parameters.json`：anchor 的训练及评估入口、GPU/端口、有效参数文件索引；明确标注根据队列、脚本与清单还原的客户端命令，不能将其当作历史进程 argv 抓取。
- `environments/`：两个实际虚拟环境的 Python 和全部已安装包版本，以及仓库原先声明的依赖。版本由打包时的 `importlib.metadata` 读取，不是实验启动时保存的锁文件；未导出环境变量、包索引凭证或 direct-URL 元数据，未安装或更改任何依赖。另附 Torch 的运行时版本和 CUDA 构建信息：采集时屏蔽全部 GPU，确认未初始化 CUDA；两个环境均为 Torch 2.6.0+cu124 / CUDA 12.4。
- `anchor/checkpoint_sha256.json`：现存初始化 `it0000`，保存端点 `it0010`、`it0020` 及对应训练目录副本的 SHA-256、大小和文件时间。包括 adapter、配置、README、优化器状态的哈希；不包含权重或优化器文件本体。哈希是本次对保留文件计算的，不冒充初始化当时的哈希。两个端点的导出副本与训练目录原件逐文件一致。
- `anchor/adapter_configs/`：三个端点的小型原始 adapter 配置。
- `models/REVISIONS.txt`：原始模型 revision 记录，不包含模型文件。
- `recorded_P0_EXECUTION.json`、`source_integrity.json`：原始执行记录与本次代码完整性核对；代码哈希同时与执行记录、anchor 训练合同一致。
- `source_inventory.json`：逐字节复制材料的来源、大小、时间和 SHA-256。
- `SECRET_SCAN.json`：本次密钥检查的范围和结论，不含密钥值。
- `SHA256SUMS`：本诊断包其他所有文件的校验和。

## 判定保持不变

Mistral 格式准入失败（约 91.1% < 95%）。Qwen anchor Δhelp 为 +10.87pp，95% 区间 [+4.06, +17.24]，与 GPU5 的约 +36pp 相差约 25pp，超出计划预期。没有重跑、替换或覆盖这些结果；原始大文件仍留在 `/data/fd/zhangrunzhe/h100_results`。

## 后续准备：尚未启动

后续拟用 GPU5 原 `team_c0 seed10 it20` checkpoint，在 H100 上执行相同开发面板。先取得原始 LoRA、来源/哈希、训练合同及当时依赖记录，核实基座 revision 和 adapter 配置。参考本包原始评估清单的 LHRSWDK 面板、开发 seed、采样参数和 Base 对照；新的诊断输出须放入独立目录，保留当前 P0 结果。这里只记录准备事项；本次没有获取 GPU5 文件、建立 SSH 连接或运行该评估。

可在本目录执行 `sha256sum -c SHA256SUMS` 核验包内文件。原始 source 路径及 checkpoint 哈希用于在保留数据的机器上核对，不要求在 GitHub 中存放大文件。
