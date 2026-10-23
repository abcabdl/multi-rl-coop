from common import *
import shutil

sync_results()
out=WT/'reports/h100/p8_parallel_launch_20261023'
out.mkdir(parents=True,exist_ok=False)
for name in ['parallel_launch.json','parallel_handoff_receipt.json','gpu_control.json','jobs.json','queue.log']:
 shutil.copy2(RUN/name,out/name)
for name in ['parallel.py','finish.py','publish_parallel.py']:
 shutil.copy2(HELPER/name,out/name)
shutil.copy2(CODE/'ops/h200/gpu_queue.py',out/'gpu_queue.py')
patch=output(['git','diff','--binary'],cwd=CODE)+'\n'
(RUN/'local_adaptations.patch').write_text(patch)
(out/'local_adaptations.patch').write_text(patch)
verified=next(HELPER.glob('parallel_queue_verified_*/PASS.txt'))
shutil.copy2(verified,out/'scheduler_test_PASS.txt')
shutil.copy2(verified.parent/'test.log',out/'scheduler_test.log')
dump(out/'reservation.json',json.loads((ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json').read_text()))
rows=[json.loads(s) for s in (DATA/'fullft/team_c0_s10_lr2e-6/iterations.jsonl').read_text().splitlines()]
dump(out/'s10_retry_health.json',dict(iterations=len(rows),last_five=[{k:r[k] for k in
 ['iteration','format_rate','sampler_logprob_abs_mean','tis_mean_weight']} for r in rows[-5:]],
 registered_format_health=min(r['format_rate'] for r in rows[-5:])>=.95))
(out/'READOUT.md').write_text('''# P8 扩大并行（进度，不是最终结果）

用户授权使用新释放的 3–7 卡，并尽量并行。4–7 已无占用和共享预约；3 卡仍在 stopclock 当前执行的资源范围中，而且随后确实进入其评估占用，因此暂不接管 2、3。

全参数 s10 学习率 2e-6 已正常完成 20/20 轮，最近五轮格式率均为 1.0；最终效应等待事先登记的同批评估。本次只转交 CPU 调度器，未中断训练，保留真实子进程退出码 0 和全部原始结果。

全参数 s11 在 GPU 4、5，s12 在 GPU 6、7 同时启动，各自训练器和推理仍分别占一张卡，20 轮、学习率 2e-6、合同与原作业命令不变。0、1 保留给队列的后续作业。

新增可热更新的 GPU 分配文件。只有确认没有其他作业显存的卡才启动新作业；同一队列同时运行的作业不能重叠占卡。CPU 测试验证动态扩卡、并行分配互斥和依赖作业只执行一次。

stopclock 当前执行结束、2、3 空闲且无其他预约后，自动扩大到八张卡。仍先完成 P3，再执行 P2 的两轮冒烟；通过后每个 32B run 维持四卡布局，资源允许时最多并行两个。种子、轮数、合同、门槛、评估次数和作业依赖都不变。

最终汇总仍由已有后台收尾作业生成并推送到 `reports/h100/p8_p2p3_recovery_20261023/`，之后停止。
''')
seal(out)
receipt=publish(out,'Expand P8 scheduling to released GPUs without changing experiment jobs')
dump(RUN/'parallel_launch_published.json',receipt)
print(json.dumps(receipt),flush=True)
