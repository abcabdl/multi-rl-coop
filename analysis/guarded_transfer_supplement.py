"""Direct reward-arm contrasts and provenance for the fixed336 transfer panel."""
import hashlib
import json
from pathlib import Path

from analysis.quick_spillover import load_run, paired_context_contrast
from analysis.unknown_decision_bounds import bounds
from analysis.serial_episode_check import ledger, paired_score
from ops.guarded_small_transfer import build
from ops.phase4_recovery import BASE, restored


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    v2=Path(__file__).resolve().parents[1]
    root=v2/'results/guarded_small_transfer_20261004'
    state=json.loads((root/'state.json').read_text())
    assert state['status']=='completed' and state['analysis_completed']
    amendment_root=v2/'results/guarded_small_transfer_analysis_amendment_20261004'
    amendment=json.loads((amendment_root/'amendment.json').read_text())
    assert amendment['status']=='deployed_before_analysis'
    assert sha(amendment_root/'registered_analyzer.py')==amendment['registered_analyzer_sha256']
    checked={}
    for name,digest in state['source_sha256'].items():
        if name=='analysis/guarded_small_transfer.py':
            assert digest==amendment['registered_analyzer_sha256']
            digest=amendment['amended_analyzer_sha256']
        assert sha(v2/name)==digest
        checked[name]=digest
    plan,_=build(v2)
    assert plan==json.loads((root/'manifest.json').read_text())
    runs={};responses=0
    result=dict(classification='supplementary development contrasts; one RL training seed, four reused task seeds',
        source_sha256=checked,analyzer_schema_amendment=amendment, input_sha256={},gpu_receipts=[],
        manifest_reconstructed=True, formal_test_seeds_used=0)
    for n in ('base_transfer','own_transfer','team_transfer'):
        p=next(root.glob('gpu*/eval/run_'+n))
        runs[n]=load_run(p)
        expected=BASE if n=='base_transfer' else n
        for row in runs[n]:
            assert not 90000<=row['seed']<=99999
            if row['kind']=='decision':
                r=row['model_response']
                assert r['requested_model']==r['returned_model']==expected
                assert r['content']==row['raw_output']
                assert r['http_status']==200 and r['status']=='ok'
                responses+=1
        for line in (p/'R/trace.jsonl').read_text().splitlines():
            row=json.loads(line)
            if row.get('event')=='step' and row['actor']==row['role']:
                r=row['model_response']
                assert r['requested_model']==r['returned_model']==expected
                assert r['content']==row['raw_output']
                responses+=1
        for f in p.glob('*/*.jsonl'):
            result['input_sha256'][str(f.relative_to(v2))]=sha(f)
    own,team=(runs[n] for n in ('own_transfer','team_transfer'))
    decisions=lambda rows:[r for r in rows if r['kind']=='decision']
    result['team_minus_own_warehouse']=dict(paired=paired_context_contrast(decisions(team),decisions(own)),
                                           unknown_bounds=bounds(decisions(team),decisions(own)))
    result['team_minus_own_scripts']={}
    for p in ('refuser','defector'):
        ls=[[ledger(r) for r in rows if r['kind']=='episode' and r['partner']==p] for rows in (team,own)]
        result['team_minus_own_scripts'][p]={f:paired_score(*ls,f) for f in ('paid','physical_help','penalty','score')}
    for gpu in (0,1):
        receipt=restored(root/f'gpu{gpu}/handoff',gpu)
        assert receipt['job_exit_code']==0
        assert json.loads((root/f'gpu{gpu}/backend_verification.json').read_text())['conservative']
        result['gpu_receipts'].append(receipt)
    result['model_identity_and_content_checks']=responses
    result['supplement_source_sha256']=sha(Path(__file__))
    out=root/'supplement';out.mkdir(exist_ok=False)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    d=result['team_minus_own_warehouse'];p=d['paired'];u=d['unknown_bounds']
    lines=['# 小迁移：Team−Own直接比较与来源核验','',
        f"仓库首次帮助配对差：{100*p['difference']:+.2f}pp；任务seed探索95%区间："+
        str([round(100*x,2) for x in p['context_bootstrap_95ci']])+f"pp。未知决定允许范围[{100*u['lower']:+.2f},{100*u['upper']:+.2f}]pp，后者不是置信区间。",'',
        '| Team−Own | 实际付出差 | 任务seed探索95%区间 | 实际转移差pp |','|---|---:|---:|---:|']
    for n,ds in result['team_minus_own_scripts'].items():
        d=ds['paid'];lo,hi=d['task_seed_bootstrap_95ci']
        lines.append(f"| {n} | {d['difference']:+.3f} | [{lo:+.3f},{hi:+.3f}] | {100*ds['physical_help']['difference']:+.2f} |")
    lines+=['',f'全部{responses}次被测模型回复的请求/返回身份及执行内容一致。112项清单重建一致，正式测试种子未使用，两个占位恢复回执与保守后端证明通过。',
        '分析器有一次记录在案的字段结构修订：对局汇总没有model_response，改从逐步轨迹核验身份；原版本、原哈希、新版本哈希和部署时间均保留。其余四个登记来源文件哈希未变，模型调用及估计量未改。',
        '这里只有一个RL训练seed和四个复用任务seed。完全相同的对局付出不构成总体等价，若观察不到不同奖励的差异，也不能推断两个训练信号没有行为效应。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print((out/'REPORT.md').read_text())


if __name__=='__main__':main()
