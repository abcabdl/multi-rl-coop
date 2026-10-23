from common import *
import shutil,ast

sync_results()
out=WT/'reports/h100/p8_launch_20261023';out.mkdir(parents=True,exist_ok=False)
for name in ['initial_provenance.json','execution_adaptations.json','jobs.json','launch.json',
             'local_adaptations.patch','bounds_published.json']:
 shutil.copy2(RUN/name,out/name)
(out/'operational_scripts').mkdir()
for p in HELPER.glob('*.py'):
 ast.parse(p.read_text());shutil.copy2(p,out/'operational_scripts'/p.name)
(out/'READOUT.md').write_text('''# P8 启动记录

CPU 未知率敏感性分析已完成并先行发布，见 bounds_published.json。
P3 已于容器 UTC 2026-10-23 03:42 启动，当前是 Qwen3-8B 全参数 team_c0 seed 10，lr=5e-6。
任务尚未完成，本包不是 P2/P3 实验结果。

只用用户最新指定的 GPU 0–3；核实 stopclock 的训练和评估队列都已完成，4–7 被 perssyco 占用。
P3 学习率按登记阶梯决定，随后用于 seed 11/12；P2 依赖 P3 完成读数并须通过 32B 冒烟关。
21 个作业的训练参数、合同、种子、轮数、判读门槛保持不变。
32B 冒烟显式核验两轮 gap≤0.02、TIS∈[0.95,1.05]、格式≥0.95、无 OOM，及真实双卡 trainer placement。
只增加 placement 日志，不改变模型加载或训练计算。

原计划假定的 LoRA s11/s12 路径已映射到现有 bounded run 的真实权重，附哈希。
P3 对 LoRA 的附带精确秩和排列检验使用全部 20 种 3 对 3 标签分配，同时报告两个事先写定的单侧方向，不择方向。
注册一致性判读保持原样；区间仍是 task-seed bootstrap，不解释为训练间不确定性。

队列与汇总/发布器各在独立 tmux 会话中运行；失败保留原结果并跳过依赖，不因结果不理想重跑。
完成后仅推送小型结果到 reports/h100/p8_p2p3_20261023/，不启动额外实验。
''')
seal(out)
receipt=publish(out,'Record bounded P8 launch on GPUs 0-3 and explicit 32B smoke gate')
dump(RUN/'launch_published.json',receipt)
print(json.dumps(receipt),flush=True)
