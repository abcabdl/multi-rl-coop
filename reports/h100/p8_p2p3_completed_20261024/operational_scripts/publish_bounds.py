from common import *
import shutil

bounds=RUN/'bounds'
registered=json.loads((DATA/'gemma9b/confirm/readout.json').read_text())
positive=[n for n,m in registered.items() if n.startswith(('own_s','team_s')) and m['help_c>0'][1]>0]
sealed=json.loads((bounds/'gemma_sealed/unknown_bounds_H.json').read_text())
robust=[n for n in positive if sealed[n]['worst_case'][1]>0]
summary=dict(original_H1_significant=positive,robust_to_unknowns=robust,robust_count=len(robust),original_count=len(positive),P1_registered_verdicts_unchanged=True)
dump(RUN/'bounds_summary.json',summary)
lines=['# P8 未知率敏感性分析','',
 'Gemma P1 封存集原有 '+str(len(positive))+' 个显著正溢出端点中，'+str(len(robust))+' 个在最坏未知回答编码下的 95% 区间仍完全大于 0。',
 '稳健端点：'+', '.join(robust)+'。own_s10 不稳健；不能把“最坏区间含 0”解释为效应不存在。',
 'Qwen H100 三个已有 Team 端点在 H、W 块的最坏情况区间均大于 0。',
 'Gemma W 块原先 5 个显著正端点中，own_s11、own_s12、team_s12 三个稳健。',
 '这项分析是描述性补充；P1 原判定不改变。原始结果未覆盖，无新训练或模型评估。','',
 '每个端点的 known-only、最坏、最好差值、未知率变化及 task-seed bootstrap 95% 区间见各子目录。','']
(RUN/'BOUNDS_READOUT.md').write_text('\n'.join(lines)+'\n')
sync_results()
out=WT/'reports/h100/p8_unknown_bounds_20261023';out.mkdir(parents=True,exist_ok=False)
for name in ['gemma_sealed','qwen_reference','gemma_dev']:
 shutil.copytree(bounds/name,out/name)
for name in ['bounds_summary.json','initial_provenance.json']:shutil.copy2(RUN/name,out/name)
shutil.copy2(RUN/'BOUNDS_READOUT.md',out/'READOUT.md')
shutil.copy2(CODE/'analysis/h_unknown_bounds.py',out/'h_unknown_bounds.py')
sources={}
for dirs in [[DATA/'gemma9b/confirm_A',DATA/'gemma9b/confirm_B'],[DATA/'qwen8b/p1_reference_20261023'],[DATA/'gemma9b/dev']]:
 for folder in dirs:
  for block in ['H','W']:
   for p in folder.glob('*_'+block+'.jsonl.gz'):sources[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
dump(out/'input_sha256.json',sources)
seal(out)
receipt=publish(out,'Report P8 unknown-response bounds for Gemma and same-panel Qwen')
dump(RUN/'bounds_published.json',receipt)
print(json.dumps(receipt),flush=True)
