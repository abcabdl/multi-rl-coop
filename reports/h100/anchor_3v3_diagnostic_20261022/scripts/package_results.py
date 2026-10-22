"""Small diagnostic package only. Preserve all original large results."""
from pathlib import Path
import datetime,hashlib,json,shutil,subprocess
ROOT=Path('/data/fd/zhangrunzhe/h100_results/anchor_diagnostic_s11_s12_20261022')
REPO=Path('/workspace/fudan/zhangrunzhe/multi-rl-coop')
CODE=Path('/workspace/fudan/zhangrunzhe/anchor_diagnostic_s11_s12_20261022')
WORKTREE=Path('/workspace/fudan/zhangrunzhe/multi-rl-coop-h100-results')
OUT=WORKTREE/'reports/h100/anchor_3v3_diagnostic_20261022'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 assert (ROOT/'job.exit').read_text().strip()=='0'
 assert (ROOT/'after_training.exit').read_text().strip()=='0'
 for s in [11,12]:assert (ROOT/f's{s}.continue.exit').read_text().strip()=='0'
 result=json.loads((ROOT/'analysis/comparison.json').read_text())
 compatible=json.loads((ROOT/'compatibility.json').read_text())
 for n,rec in compatible['endpoints'].items():
  p=Path(rec['path'])
  assert sha(p/'adapter_model.safetensors')==rec['weights_sha256'],n
  assert sha(p/'adapter_config.json')==rec['config_sha256'],n
 for name,digest in compatible['evaluated_sources_sha256'].items():assert sha(REPO/name)==digest,name
 freeze=json.loads((ROOT/'analysis_plan_provenance.json').read_text())
 for name,digest in freeze['files'].items():assert sha(Path(name))==digest,name
 OUT.mkdir(exist_ok=False)
 copies=[]
 def copy(p,name):
  target=OUT/name;target.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(p,target);assert sha(p)==sha(target)
  copies.append({'source':str(p),'target':name,'sha256':sha(target),'bytes':target.stat().st_size})
 for name in ['run_plan.json','compatibility.json','initialization_receipt.json','preupdate_path_failure.json','preupdate_http_receipt_correction.json','second_family_access.json','environment_versions.json','environment_comparison.json','base_weight_sha256.json','analysis_plan_provenance.json','s11.launch.log','s12.launch.log','s11.continue.log','s12.continue.log','s11.started','s12.started','s11.continue_started','s12.continue_started','s11.exit','s12.exit','s11.continue.exit','s12.continue.exit','s11.continue.finished','s12.continue.finished','eval.started','eval.finished','eval.launch.log','job.exit']:
  copy(ROOT/name,name)
 for name in ['analyze.py','permutation.py','preflight_eval.py','launch_eval_once.sh','train_s11_once.sh','train_s12_once.sh','continue_s11_preupdate.sh','continue_s12_preupdate.sh','check_second_family.py','after_training_once.sh','package_results.py']:
  copy(CODE/name,'scripts/'+name)
 for name in ['comparison.json','artifact_sha256.json']:copy(ROOT/'analysis'/name,name)
 copy(next((ROOT/'eval').glob('manifest_*.json')),'evaluation_manifest.json')
 copy(next((ROOT/'eval').glob('serve_*/server_command.json')),'evaluation_server_command.json')
 for name in ['base','base_b','gpu5_s10','gpu5_s11','gpu5_s12','h100_s10','h100_s11','h100_s12']:
  copy(ROOT/'eval'/f'{name}_summary.json','endpoint_summaries/'+name+'.json')
 for s in [11,12]:
  p=ROOT.parent/f'qwen8b/runs/bounded_team_c0_s{s}_20261022'
  for name in ['iterations.jsonl','training_contract.json','config_train_team_c0.json']:
   copy(p/'run'/name,f'h100_s{s}/'+name)
  chunks=sorted(p.glob('chunk_*'))
  assert len(chunks)==2
  copy(chunks[0]/'client/job.log',f'h100_s{s}/preupdate_client_failure.log')
  copy(chunks[1]/'serve/server_command.json',f'h100_s{s}/training_server_command.json')
  copy(chunks[1]/'client/job.log',f'h100_s{s}/training_client.log')
  server_text=(chunks[0]/'serve/server.log').read_text()
  successful=[x for x in server_text.splitlines() if 'Received request' in x]
  assert successful and all('lora_request: None' in x for x in successful)
  failures={'chat_http_200':server_text.count('POST /v1/chat/completions HTTP/1.1" 200 OK'),'successful_logged_requests_all_base':True,'chat_http_400':server_text.count('POST /v1/chat/completions HTTP/1.1" 400 Bad Request'),'preupdate_server_log_sha256':sha(chunks[0]/'serve/server.log')}
  (OUT/f'h100_s{s}/preupdate_server_receipt.json').write_text(json.dumps(failures,indent=2)+'\n')
 for name,rec in compatible['endpoints'].items():copy(Path(rec['path'])/'adapter_config.json','adapter_configs/'+name+'.json')
 copy(ROOT.parent/'gpu5_team20_s11_s12_receive_20261022.log','transfer_receipt.log')
 for name in ['ARCHIVE_SHA256SUMS','GPU5_TEAM20_S11_SHA256SUMS','GPU5_TEAM20_S12_SHA256SUMS']:
  copy(REPO/'ops/yixin/transfer'/name,'transfer/'+name)
 copy(REPO/'reports/H100_ANCHOR_DIAGNOSTIC_20261022.md','registered_diagnostic.md')
 training_summary={}
 for name,rec in compatible['endpoints'].items():
  log=Path(rec['path']).parent.parent/'run/iterations.jsonl'
  rows=[json.loads(x) for x in log.read_text().splitlines()]
  first20=[x for x in rows if x['iteration']<=20]
  assert [x['iteration'] for x in first20]==list(range(1,21)),name
  keys=['own_mean','team_mean','help_rate','own_completed','format_rate','sampler_logprob_abs_mean','grad_norm','max_memory_gb']
  training_summary[name]={'source':str(log),'full_source_sha256':sha(log),'total_source_rows':len(rows),'selected_iteration':20,'iteration20':{k:first20[-1][k] for k in keys if k in first20[-1]},'mean_last5':{k:sum(x[k] for x in first20[-5:])/5 for k in keys if k!='grad_norm' and all(k in x for x in first20[-5:])},'all_first20_prompt_token_mismatches':sum(x.get('prompt_token_mismatches',0) for x in first20)}
 (OUT/'training_summary.json').write_text(json.dumps(training_summary,indent=2)+'\n')
 context=['','## Execution and provenance','','The original GPU5 s11/s12 release archives and every received file passed checksums. All six it20 adapters have compatible normalized configs, 504 tensor names/shapes/dtypes, rank and Qwen3-8B dimensions; tokenizer handling matches the explicit Base. Initial s11/s12 adapter hashes exactly match the registered GPU5 hashes.',
 'Both added runs use the unchanged P0 contract and same-card inference/trainer layout, physical GPU 4 for s11 and GPU 5 for s12. Stopclock is configured for GPUs 0–3; allocations were checked and kept disjoint. Evaluation uses a single conservative vLLM service on GPU 5, listening only on 127.0.0.1:21450.',
 'The first launch of each run failed before any completed rollout or optimizer update: Transformers inferred DiaTokenizer from the directory name containing diagnostic. Policy chat requests failed HTTP400 during preprocessing; each failed startup also completed 8 Base-partner requests. No completed rollout or optimizer update was produced. preupdate_http_receipt_correction.json corrects the overly broad initial incident wording. Direct CPU reproduction confirmed this path heuristic. The existing files were moved into the original qwen8b/runs layout; tokenizer fallback was verified and the same two jobs continued. No parameters, seeds, model files, prompts, thresholds or sampling settings changed. Both failure logs are retained, and this operational correction did not add a trained model or evaluation attempt.',
 'Original GPU5 logs/configs may include a later continuation; this diagnostic selects only each verified saved it0020 adapter. training_summary.json reports the first 20 training iterations and explicitly identifies any longer source log.',
 'Training source hashes match the prior P0 adaptations. The historical GPU5 source reconstruction/replay audit at ../training_source_audit_20261022/READOUT.md (2eec7be) found no active algorithm change for this configuration, including all 320 c0 tasks and 128 first-rollout episodes. It supersedes the older crosscheck caveat that historical sources were unavailable. Numerical, sampling and scheduling paths remain possible environmental differences.',
 'The original development manifest and every recorded focal generation parameter were checked, with no sealed task seeds. The analysis code and contrast definitions were hashed before model evaluation. All task-bootstrap primary H and L score/completion contrasts agree with the unchanged repository readout functions. Training-model rank-sum permutations enumerate all 20 assignments, with average ranks for ties and the observed assignment included.',
 'All raw outputs and original results remain under /data/fd/zhangrunzhe. This package contains only summaries, full small iteration logs, startup parameters, dependency versions and artifact hashes. It contains no checkpoints, optimizer state, rollouts or model weights. No outcome-driven rerun, additional training, extension or P1–P3 was launched.','','## Second model family','','Current HF credential discovery found no available token. Both Llama-3.1-8B-Instruct and Gemma-2-9B-it returned HTTP401 (GatedRepo) for config and first weight shard. Public metadata access alone does not establish download access. Gemma2 declares SupportsLoRA in installed vLLM 0.8.5; runtime compatibility is untested. No weight download, gate evaluation or P1 was started. OLMo2 LoRA remains unsupported in vLLM 0.8.5; the prior Mistral format gate failure remains unchanged.','','Completed once; P1–P3 remain paused and GPUs 4/5 are released after service exit.']
 closest=result['comparisons']['gpu5_s12_minus_h100_s12']['H.c>0.help_known_state_mean']
 context += ['', 'The separation is based on the ordering of six trained-model point estimates. The closest matched pair (s12) differs by '+f"{100*closest['difference']:+.3f} pp [{100*closest['ci95'][0]:+.3f}, {100*closest['ci95'][1]:+.3f}]"+'; its task-seed interval includes zero. H100 has a sizable seed spread. Thus the registered rank result is a limited environment-difference signal, not evidence that every matched-seed difference is individually resolved or that training randomness is absent.']
 (OUT/'READOUT.md').write_text((ROOT/'analysis/READOUT.md').read_text()+'\n'+'\n'.join(context)+'\n')
 (OUT/'package_provenance.json').write_text(json.dumps({'packaged_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'execution_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),'registered_main_commit':'af88bc4','root':str(ROOT),'exactly_two_added_trained_models':True,'one_evaluation_batch':True,'unchanged_source_after_execution':True,'pre_evaluation_readout_hash_verified':True,'copies':copies},indent=2)+'\n')
 print('Packaged',OUT,'bytes',sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))

if __name__=='__main__':main()
