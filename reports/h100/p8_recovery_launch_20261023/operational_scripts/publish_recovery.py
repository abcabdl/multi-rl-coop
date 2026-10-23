from common import *
import shutil

sync_results()
out=WT/'reports/h100/p8_recovery_launch_20261023'
out.mkdir(parents=True,exist_ok=False)
for name in ['recovery.json','execution_adaptations.json','jobs.json','jobs_p3.json','launch.json','local_adaptations.patch']:
 shutil.copy2(RUN/name,out/name)
for name in ['common.py','recover.py','finish.py','check_32b_smoke.py','publish_recovery.py']:
 folder=out/'operational_scripts';folder.mkdir(exist_ok=True)
 shutil.copy2(HELPER/name,folder/name)
shutil.copy2(CODE/'ops/h200/eval_full.sh',out/'eval_full.sh')
previous=DATA/'p8_20261023'
shutil.copy2(previous/'queue.log',out/'previous_queue.log')
shutil.copy2(previous/'queue_result.json',out/'previous_queue_result.json')
shutil.copy2(RUN/'queue.log',out/'launch_queue.log')
archive=Path(json.loads((RUN/'recovery.json').read_text())['failed_gate_archive'])
for name in ['server.log','server_command.json']:
 p=next(archive.rglob(name));shutil.copy2(p,out/('failed_'+name))
dump(out/'reservation_at_launch.json',json.loads((ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json').read_text()))
rows=[json.loads(s) for s in (DATA/'fullft/team_c0_s10_lr5e-6/iterations.jsonl').read_text().splitlines()]
dump(out/'initial_s10_health.json',dict(iterations=len(rows),last_five=[{k:r[k] for k in
 ['iteration','format_rate','sampler_logprob_abs_mean','tis_mean_weight']} for r in rows[-5:]],
 registered_health=min(r['format_rate'] for r in rows[-5:])>=.95))
(out/'READOUT.md').write_text('''# P8 恢复执行（非完成报告）

P3 的首个全参数 seed 10（5e-6）已完成 20 轮。随后开发评估在启动 Base vLLM 时失败，尚未评估任何端点；P2 尚未开始。原部分报告为 `1ed742f`。

失败队列将评估分配到 GPU 2；stopclock 的新 rem2 队列实际占用 2、3。恢复阶段只使用空闲的 0、1，并写入共享 GPU 预约文件。完整保留原队列状态、日志、检查点及失败服务目录。

为避免全参数评估中两个服务争用显存，Base 与全参数 policy 分别使用已分配的两张 GPU，每个服务利用率 0.75；模型、推理环境、解码参数、面板、合同和门槛不变。新的队列端口从 25000 开始，仍仅监听 127.0.0.1。

恢复时继承且跳过两个 `.done` 作业：预检查及已经完成的 s10 训练。只接续未开始的开发评估，再按登记的学习率阶梯和依赖执行。首个 s10 后五轮格式率低于 95%，按原阶梯属于不健康，预期选择 2e-6；不将完成训练等同于训练健康。

P3 在 0、1 上串行接续。P2 必须等 stopclock 当前执行结束、0–3 显存空闲且无其他预约，才能使用四张卡进入原两轮冒烟；冒烟不通过就停止 P2。不会使用 4–7，不重跑已完成的训练或已完成的评估。

恢复执行由独立 tmux 作业持续运行，结束后自动整理小型汇总到 `reports/h100/p8_p2p3_recovery_20261023/`，检查密钥并推回 h100-results，然后停止。
''')
seal(out)
receipt=publish(out,'Record P8 recovery after evaluation startup GPU conflict')
dump(RUN/'recovery_launch_published.json',receipt)
print(json.dumps(receipt),flush=True)
