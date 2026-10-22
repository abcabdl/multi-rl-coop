"""Local CPU closure after the independent pair, verified mirror and real GPU restoration."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time

V2=Path(__file__).resolve().parents[1]
PRE=V2/'results/seed3_replication_preflight_20261004'
ROOT=V2/'results/guarded_seed3_replication_20261004'
REMOTE='/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2'


def save(p,obj):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,indent=2)+'\n');q.replace(p)


def main():
    source=V2/'analysis/phase4_seed3_closure.py'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    state=dict(status='waiting',started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        analyzer_sha256=digest,no_gpu_calls=True)
    path=PRE/'closure_state.json';save(path,state)
    try:
        while not (PRE/'local_completion.json').exists():time.sleep(60)
        receipt=json.loads((PRE/'local_completion.json').read_text())
        assert receipt['status']=='completed',receipt
        assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
        state.update(status='analyzing');save(path,state)
        with (PRE/'closure_analysis.log').open('x') as log:
            subprocess.run(['python3','-m','analysis.phase4_seed3_closure'],cwd=V2,
                stdout=log,stderr=subprocess.STDOUT,check=True)
        gpu=subprocess.check_output(['ssh','gpu5','nvidia-smi -i 0,1 --query-gpu=index,memory.used --format=csv,noheader'],text=True)
        assert len(gpu.strip().splitlines())==2 and all(int(s.split(',')[1].split()[0])>=20000 for s in gpu.strip().splitlines()),gpu
        save(ROOT/'closure/gpu_restoration_live.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu=gpu))
        now=datetime.datetime.now(datetime.timezone.utc).isoformat()
        result=json.loads((ROOT/'closure/closure.json').read_text())
        lines=['# Phase4收尾完成记录','',f'结束核验时间：{now}。',
            '', '新seed3两条c0臂固定10轮、行为432项、T1学习576局及seed1/3比较均完成；概率、完整回放、健康、合同独立性、适配器身份与本地镜像通过。两卡现场占位≥20000MiB。',
            '', '**修订范围内的Phase4工程pilot已完成；原完整四臂学习、新LLM伙伴、新任务机制门槛未全部通过。Phase5尚未开始。**',
            '', '| 学习目标 | seed1 | seed3 | 两seed等权均值 |', '|---|---:|---:|---:|']
        for k in ('own minus base/own','team minus base/team'):
            d=result['matched_learning'][k];s=d['per_training_seed']
            lines.append(f"| {k} | {s['1']:+.3f} | {s['3']:+.3f} | {d['difference']:+.3f} |")
        lines+=['','| 首次帮助比较 | 两seed共同有效网格差pp | 未知允许范围pp | Refuser付出差 |','|---|---:|---:|---:|']
        for k,d in result['behavior'].items():
            u=d['full_panel_unknown_bounds']
            lines.append(f"| {k} | {100*d['joint_known_first_help']['difference']:+.2f} | [{100*u['lower']:+.2f},{100*u['upper']:+.2f}] | {d['refuser_paid']['difference']:+.3f} |")
        lines+=['', '两个训练seed不足以作训练总体等价推断；未知允许范围不是置信区间。每seed原始结果与T0技能、共同任务条件区间见[收尾分析](../results/guarded_seed3_replication_20261004/closure/REPORT.md)和[独立比较](../results/guarded_seed3_replication_20261004/comparison/REPORT.md)。',
            '', 'SFT三seed有初步帮助/非回报队友付出溢出；RL的目标学习、帮助和技能按指标分列，不能把收益提升等同有成本帮助变化。迁移范围仍是正成本、脚本策略和词汇包装；未见LLM及新完整机制未验证。',
            '', '下一步完成Phase5正式独立任务清单、训练重复/精度预算、交叉不确定性和多重/未知等价分析实现，再按完整登记执行。未自动排队第三训练seed、LR或正式实验。']
        report='\n'.join(lines)+'\n';(V2/'reports/PHASE4_CLOSURE_OUTCOME_20261004.md').write_text(report)
        summary='# 最新状态：Phase4修订范围收尾已完成\n\n'+report.split('\n',2)[2]+'\n---\n\n'
        for name in ['reports/CURRENT_STATUS.md','TRACKER.md','reports/NEXT_PLAN_SMALL_FIRST_20261004.md']:
            p=V2/name
            text=summary if name.startswith('reports/') else summary.replace('../results/','results/')
            p.write_text(text+p.read_text())
        p=V2/'results/continuation_state_20261004.json';s=json.loads(p.read_text())
        s.update(at=now,active={},phase4=dict(status='completed_revised_scope',full_original_scope_passed=False,
            training_seeds=[1,3],closure=str(ROOT.relative_to(V2)/'closure/REPORT.md'),
            mirror_verified_files=receipt['verified_files'],gpu_restored=True),
            pending=['Phase5 full registration: independent formal grid, train/task precision budget and analysis implementation',
                     'Novel LLM and new task mechanisms remain unvalidated, outside revised scope; no screening queued'])
        save(p,s)
        files=[str(p.relative_to(V2)) for p in (ROOT/'closure').glob('*') if p.is_file()]
        files+=['reports/PHASE4_CLOSURE_OUTCOME_20261004.md','reports/CURRENT_STATUS.md',
                'reports/NEXT_PLAN_SMALL_FIRST_20261004.md','reports/P4_SCOPE_AND_FORMAL_DESIGN_20261004.md',
                'TRACKER.md','results/continuation_state_20261004.json',
                'results/phase4_precision_design_20261004/precision.json','results/phase4_precision_design_20261004/REPORT.md']
        for f in files:
            destination=REMOTE+'/'+str(Path(f).parent)
            subprocess.run(['ssh','gpu5','mkdir','-p',destination],check=True)
            subprocess.run(['scp',str(V2/f),'gpu5:'+REMOTE+'/'+f],check=True)
        hashes={f:hashlib.sha256((V2/f).read_bytes()).hexdigest() for f in files}
        script='from pathlib import Path\nimport hashlib,json\nv=Path('+repr(REMOTE)+')\nh='+repr(hashes)+'\nassert all(hashlib.sha256((v/f).read_bytes()).hexdigest()==x for f,x in h.items())\nprint(json.dumps(dict(verified_files=len(h))))\n'
        r=subprocess.run(['ssh','gpu5','python3','-'],input=script,text=True,capture_output=True,check=True)
        save(PRE/'closure_mirror_sha256.json',hashes)
        state.update(status='completed',ended_at=now,closure_mirror_verified=json.loads(r.stdout),gpu=gpu)
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:save(path,state)


if __name__=='__main__':main()
