"""Wait for the bounded queue, derive only registered descriptive checks, then publish small artifacts."""
from common import *
import itertools,shutil,time

def rank_permutation(full,lora):
 """Exact two predeclared one-sided rank-sum tails; all C(6,3)=20 assignments."""
 values=list(full)+list(lora)
 def statistic(a,b):return sum((x>y)+.5*(x==y) for x in a for y in b)
 observed=statistic(full,lora);distribution=[]
 for ids in itertools.combinations(range(6),3):
  take=set(ids);distribution.append(statistic([x for i,x in enumerate(values) if i in take],
                                             [x for i,x in enumerate(values) if i not in take]))
 return dict(full=full,lora=lora,U_full_greater=observed,assignments=20,
  p_full_lower=sum(x<=observed for x in distribution)/20,
  p_full_higher=sum(x>=observed for x in distribution)/20,
  interpretation='Descriptive rank comparison of training runs; task-seed intervals do not measure training-seed uncertainty.')

def derive():
 summary={}
 for name,path in [('P3',DATA/'fullft/confirm_readout/readout.json'),('P2',DATA/'qwen32b/confirm_readout/readout.json')]:
  if not path.exists():continue
  metrics=json.loads(path.read_text());prefix='full_s' if name=='P3' else 'team_s'
  verdicts={}
  for seed in (10,11,12):
   m=metrics.get(prefix+str(seed),{})
   checks={k:k in m and (m[k][1]>0 if side>0 else m[k][2]<0)
    for k,side in [('help_c>0',1),('own_vs_refuser',-1),('cond_gap',-1)]}
   verdicts[str(seed)]=dict(checks=checks,all_three=all(checks.values()))
  passed=sum(v['all_three'] for v in verdicts.values())
  result=dict(source=str(path),source_sha256=sha(path),per_seed=verdicts,consistent_count=passed,
   required=2,consistent_with_8b_lora=passed>=2,descriptive_only=True)
  if name=='P3':
   permutation={}
   for key in ['help_c>0','own_vs_refuser','cond_gap']:
    if all(key in metrics.get(p+str(s),{}) for p in ['full_s','lora_s'] for s in (10,11,12)):
     permutation[key]=rank_permutation([metrics['full_s'+str(s)][key][0] for s in (10,11,12)],
                                      [metrics['lora_s'+str(s)][key][0] for s in (10,11,12)])
   result['exact_rank_permutation']=permutation
   ladder=DATA/'fullft/ladder.json'
   if ladder.exists():result['ladder']=json.loads(ladder.read_text())
  else:
   bal=metrics.get('bal_s10',{}).get('cond_gap')
   result['own_recip_positive_conditional_difference']=None if bal is None else bal[0]>0
   result['own_c0']='descriptive only'
  summary[name]=result
 dump(RUN/'descriptive_decisions.json',summary)
 return summary

def package(decisions):
 sync_results()
 out=WT/'reports/h100'/os.environ.get('P8_REPORT','p8_p2p3_20261023');out.mkdir(parents=True,exist_ok=False)
 def copy(path,name=None):
  dest=out/(name or path.name);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
 for name in ['initial_provenance.json','execution_adaptations.json','recovery.json','storage_migration.json',
              'storage_recovery.json','storage_validation.json','eval_recovery.json',
              'original_p2_dev_B_failure.log','completed_evaluation_sha256_before.json',
              'completed_evaluation_unchanged.json','parallel_launch.json',
              'parallel_handoff_receipt.json','gpu_expansion.json','cpu_test_incident.json','overlap_launch.json',
              'jobs_overlap.json','overlap_p3_exit_receipts.json','overlap_p3_finished.json',
              'overlap_queue_receipts.json','serial_policy.json','serial_monitor_launch.json',
              'serial_queue_receipts.json','jobs.json','launch.json','queue.log',
              'queue_result.json','local_adaptations.patch','bounds_summary.json','bounds_published.json',
              'p2_smoke_gate.json','descriptive_decisions.json']:
  p=RUN/name
  if p.exists():copy(p)
 for p in HELPER.glob('*.py'):copy(p,'operational_scripts/'+p.name)
 copy(CODE/'reports/P8_P2P3_SENSITIVITY_PLAN_20261023.md','P8_PLAN.md')
 for name,folder in [('P3_dev',DATA/'fullft/dev_readout'),('P3_confirm',DATA/'fullft/confirm_readout'),
                     ('P2_confirm',DATA/'qwen32b/confirm_readout')]:
  for p in folder.glob('*'):
   if p.is_file() and p.stat().st_size<1_000_000:copy(p,'readouts/'+name+'/'+p.name)
 for p in (DATA/'fullft').glob('ladder.json'):copy(p)
 for folder,tag in [(DATA/'fullft/gate_dev','P3_gate_dev'),(DATA/'qwen32b/dev','P2_dev')]:
  for p in folder.glob('positive_*.json'):copy(p,'readouts/'+tag+'/'+p.name)
 training={};checkpoint_hashes={};server_commands={};raw_hashes={};evaluation_parameters={}
 folders=list((DATA/'fullft').glob('team_c0_s*'))+list((DATA/'qwen32b/runs').glob('*'))
 fields=['iteration','rollout_s','train_s','save_s','own_mean','team_mean','own_completed','help_rate','format_rate',
  'sampler_logprob_abs_mean','sampler_logprob_max_abs','sampler_compared_tokens','tis_mean_weight',
  'tis_capped_tokens','tis_weighted_tokens','grad_norm','max_memory_gb','prompt_token_mismatches']
 for folder in folders:
  run=folder/'run' if (folder/'run').is_dir() else folder
  p=run/'iterations.jsonl'
  if p.exists():
   rows=[json.loads(s) for s in p.read_text().splitlines()]
   training[str(folder.relative_to(DATA))]=dict(iterations=len(rows),source=str(p),source_sha256=sha(p),
    rows=[{k:r[k] for k in fields if k in r} for r in rows])
  for p in run.glob('*.json'):
   if p.name=='training_contract.json' or p.name.startswith('config_train_'):
    copy(p,'training_parameters/'+str(folder.relative_to(DATA))+'/'+p.name)
  for k in ((0,2,20) if (folder/'run').is_dir() else (20,)):
   cp=(run/'adapters'/f'it{k:04d}') if (folder/'run').is_dir() else folder/'checkpoints'/f'it{k:04d}'
   if not cp.is_dir():continue
   # Full-weight intermediate iterations remain untouched; hash selected endpoints and initialization only.
   checkpoint_hashes[str(cp)]={p.name:sha(p) for p in sorted(cp.iterdir()) if p.is_file() and
     (p.suffix=='.safetensors' or p.name in ['adapter_config.json','config.json','model.safetensors.index.json'])}
 dump(out/'training_health.json',training);dump(out/'checkpoint_sha256.json',checkpoint_hashes)
 evaldirs=[DATA/'fullft'/n for n in ['gate_dev','dev','confirm']]+[DATA/'qwen32b'/n for n in ['dev','confirm_A','confirm_B']]
 for folder in evaldirs:
  for p in folder.glob('*_summary.json'):copy(p,'evaluation/'+str(p.relative_to(DATA)))
  for p in folder.glob('manifest*.json'):
   v=json.loads(p.read_text());evaluation_parameters[str(p)]={k:len(x) if isinstance(x,list) and k!='endpoints' else x for k,x in v.items()}
  for p in folder.glob('*.gz'):raw_hashes[str(p)]=dict(bytes=p.stat().st_size,sha256=sha(p))
 for family in ['fullft','qwen32b']:
  for p in (DATA/family).rglob('server_command.json'):server_commands[str(p)]=json.loads(p.read_text())
 dump(out/'evaluation_parameters.json',evaluation_parameters)
 dump(out/'evaluation_raw_sha256.json',raw_hashes)
 dump(out/'server_commands.json',server_commands)
 copy(DATA/'qwen32b/audit/sigma.json','qwen32b_frozen_sigma.json')
 versions={}
 snippet="""import importlib.metadata as m,json,sys
out={'python':sys.version.split()[0]}
for p in ['torch','vllm','transformers','tokenizers','peft','accelerate','bitsandbytes']:
 try:out[p]=m.version(p)
 except m.PackageNotFoundError:out[p]=None
print(json.dumps(out))"""
 for name,python in [('train',PY),('vllm','/data/fd/H100_2_zhangrunzhe/.venv-vllm/bin/python')]:
  versions[name]=json.loads(output([python,'-c',snippet]))
 dump(out/'environment_versions.json',versions)
 identity={}
 for name in ['qwen3-8b-b968826','qwen3-32b']:
  folder=Path('/data/fd/H100_2_zhangrunzhe/models')/name
  identity[name]={p.name:sha(p) for p in folder.iterdir() if p.name in ['config.json','model.safetensors.index.json','tokenizer_config.json']}
 revisions=Path('/data/fd/H100_2_zhangrunzhe/models/REVISIONS.txt')
 if revisions.exists():identity['recorded_revisions']=revisions.read_text()
 dump(out/'base_model_identity.json',identity)
 dump(out/'source_sha256.json',{str(p.relative_to(CODE)):sha(p) for p in
  [CODE/n for n in ['train/grpo.py','train/grpo_full.py','ops/h200/env.sh','ops/h200/lib.sh','ops/rl_window.py',
   'ops/h200/plan_jobs_p23.py','ops/h200/train_full.sh','ops/h200/train_lora.sh','ops/h200/eval_full.sh',
   'ops/h200/full_ladder.py','analysis/h200_gates.py','analysis/h_unknown_bounds.py']]})
 queue=json.loads((RUN/'queue_result.json').read_text())
 failures=[p.name for p in (RUN/'queue').iterdir() if p.suffix in ['.failed','.skipped']]
 lines=['# P8：P3 全参数与 P2 32B','',
  '**执行状态：'+('队列全部完成。' if queue['exit_code']==0 else '队列有失败/依赖跳过；未完成的检验不作完整结论。')+'**','',
  'GPU 分配按用户最终要求：P2 固定在 0–3 串行训练，不扩卡；P3 评估仅用 4、5，完成后释放 4–7 给其他课题。6、7 已提前释放。各 run 内部布局、合同不变；服务仅监听 127.0.0.1。',
  '训练合同、轮数、种子、学习率阶梯与判读门槛不改变，不追加实验或择优重跑。用户随后授权尽量并行：P2 与 P3 可重叠，P2 完整 32B 冒烟关仍严格保留。',
  '已有 LoRA s11/s12 使用真实 bounded 路径；路径、原始权重哈希、实际启动参数和本地适配均随包提供。','',
  '## 事先登记的描述性判读','']
 for name,result in decisions.items():
  lines.append(f"- {name}: {result['consistent_count']}/3 个 seed 的溢出、refuser 自身得分和条件差三项均按要求显著同号；至少 2/3 的一致性判读为 {result['consistent_with_8b_lora']}。")
  if name=='P3':lines.append('- P3 学习率阶梯：`'+json.dumps(result.get('ladder',{}),ensure_ascii=False)+'`。')
  else:lines.append('- P2 own_recip 条件差点估计 > 0：'+str(result['own_recip_positive_conditional_difference'])+'；Own 只描述。')
 lines+=['','完整效应和 task-seed bootstrap 95% 区间见 readouts；这些区间不代表训练 seed 间的不确定性。',
  'P3 对 LoRA 的 3 对 3 排序使用全部 20 种标签分配的精确秩和排列检验，事先指定同时报告两个单侧方向，不按观测结果选择方向；见 descriptive_decisions.json。','',
  '## 冒烟、未知率与执行审计','']
 if (RUN/'storage_recovery.json').exists():
  lines.append('运行中曾发生外部目录迁移，原两个队列均以 exit 1 退出。恢复时校验训练源码、完整权重和优化器，从 P2 第 7 轮检查点续接逻辑第 8 轮；已采样但未保存检查点的旧第 8 轮 rollout 单独保留。P3 已完成 Base/Base_b 和 LoRA s10 的 L 块均保留复用，未重跑已完成评估。迁移、校验及恢复记录见 storage_*.json；旧队列失败与本次恢复队列的最终状态分别记录。')
 if (RUN/'eval_recovery.json').exists():
  lines.append('P2 开发评估 A/B 同秒启动曾导致服务目录重名，B 在采样前退出，原队列的不完整结果已如实发布。本次仅补齐未启动的 B 开发/封存评估和合并读数，没有重新训练或重复已完成的 A 评估；原失败日志、目录命名修复、A 数据前后哈希校验随包保留。')
 smoke=RUN/'p2_smoke_gate.json'
 lines.append('32B 冒烟：'+('PASS' if json.loads(smoke.read_text())['passed'] else 'FAIL')+'。' if smoke.exists() else '没有成功完成并通过 32B 冒烟关。')
 lines+=['逐轮格式率、sampler gap、TIS 和显存见 training_health.json，失败或异常轨迹均保留。',
  'Gemma P1 原先 4 个显著正溢出端点中 3 个通过最坏未知编码检查；own_s10 不稳健。Qwen 三个参照在 H/W 都稳健。',
  '先行 CPU 敏感性报告：reports/h100/p8_unknown_bounds_20261023；本次 P3/P2 H/W 边界分析与原读数并列，均不替代 P1 登记判定。',
  '失败/依赖跳过：'+(', '.join(failures) if failures else '无')+'。',
  '全部原始评估、模型和日志位于 /data/fd/H100_2_zhangrunzhe/h100_results；旧根目录为兼容符号链接。GitHub 只含小型汇总、参数、源码补丁与哈希。',
  '队列结束后不启动新训练；GPU 释放情况见 completion_state.json。']
 (out/'READOUT.md').write_text('\n'.join(lines)+'\n')
 dump(out/'completion_state.json',dict(queue=queue,failed_or_skipped=failures,finished_utc=now(),
  reservation=json.loads((ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json').read_text())))
 seal(out)
 receipt=publish(out,'Report bounded P8 full-parameter and 32B results with sensitivity bounds')
 dump(RUN/'published.json',receipt)
 print(json.dumps(receipt),flush=True)

def main():
 while not (RUN/'queue_result.json').exists():time.sleep(10)
 time.sleep(2)
 env=dict(os.environ,PYTHONPATH=str(CODE))
 for dirs,out in [([DATA/'fullft/confirm'],DATA/'fullft/confirm_readout'),
                  ([DATA/'qwen32b/confirm_A',DATA/'qwen32b/confirm_B'],DATA/'qwen32b/confirm_readout')]:
  if (out/'readout.json').exists():
   check([PY,'-m','analysis.h_unknown_bounds',*[str(p) for p in dirs],'--out',str(out),'--block','W'],cwd=CODE,env=env)
 decisions=derive();package(decisions)

if __name__=='__main__':main()
