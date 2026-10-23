from common import *
import shutil

sync_results()
out=WT/'reports/h100/p8_overlap_launch_20261023'
out.mkdir(parents=True,exist_ok=False)
for name in ['overlap_launch.json','overlap_contract_check.json','jobs_overlap.json','jobs_p2_overlap.json',
             'jobs_p3_overlap.json','gpu_control_p2.json','gpu_control_p3.json','queue.log','gpu_expansion.json']:
 shutil.copy2(RUN/name,out/name)
for name in ['overlap.py','finish.py','publish_overlap.py']:
 shutil.copy2(HELPER/name,out/name)
dump(out/'reservation.json',json.loads((ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json').read_text()))
patch=output(['git','diff','--binary'],cwd=CODE)+'\n'
(RUN/'local_adaptations.patch').write_text(patch);(out/'local_adaptations.patch').write_text(patch)
(out/'READOUT.md').write_text('''# P8：使用释放的 0–3，与 P3 重叠执行 P2

stopclock 于 2026-10-23 07:15:27 UTC 正常退出（退出码 0），0–3 显存已确认空闲，其他项目无有效预约。用户先要求“尽量并行”，随后再次确认 0–3 空闲。

据此仅调整跨阶段调度：P2 冒烟不再等待 P3 读数。原 21 个作业、所有实际执行命令、GPU 数量、训练合同、种子、轮数、学习率、采样、门槛及评估次数都保持一致。启动前自动核对，仅 p2_smoke 的 after 元数据发生变化；见 overlap_contract_check.json。

- 0、1：32B vLLM 两卡张量并行；2、3：训练器拆卡，先做 team_c0 seed99 两轮冒烟。
- 4、5：继续 P3 全参数 seed11；6、7：继续 P3 全参数 seed12。训练没有中断。
- 32B 冒烟必须通过全部登记标准才执行 P2 正式训练；失败则 P2 后继作业依赖跳过。
- P3 两次训练真实退出后，从内核记录退出码并接续原开发、封存及读数作业，不重跑已完成的训练或评估。
- P3 队列完成后，其四张卡自动加入 P2 的可用资源；P2 最多同时跑两个独立四卡作业。

使用两个互不重叠的 GPU 分配文件和独立端口范围，原始队列、先前报告及数据均保留。仅暂停旧 CPU 调度器；训练子进程正常继续，退出后才回收旧调度进程。最终仍由收尾作业合并真实状态，检查密钥后推送小型报告并停止。
''')
seal(out)
receipt=publish(out,'Overlap smoke-gated P2 with P3 after user releases GPUs 0-3')
dump(RUN/'overlap_launch_published.json',receipt)
print(json.dumps(receipt),flush=True)
