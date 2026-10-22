"""Paired held-out script check; physical costs, unknown decisions and full replay kept distinct."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('SPLITORDER_DISPLAY', 'v3')
from analysis.quick_spillover import load_run, mean
from analysis.serial_episode_check import ledger, paired_score, timing
from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.render import render
from splitorder.scripted import ScriptedPolicy


def replay_trace(path, name):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row['episode_id']].append(row)
    steps = replies = 0
    for rows in groups.values():
        first, final = rows[0], rows[-1]
        assert first['event']=='episode_start' and final['event']=='episode_summary' and final['status']=='ok'
        env = SplitOrder(make_instance(first['seed'],first['variant'],first['skin'],first['c'],first['b'],
                                      first['role'],protocol_version='splitorder-v2',difficulty='L1'))
        partner = ScriptedPolicy(first['partner'],first['partner_seed'])
        for row in rows[1:-1]:
            assert row['event']=='step' and env.actor==row['actor']
            assert env.prepare_turn()==row['automatic_before']
            assert render(env.observe())==row['prompt']
            if row['actor']!=first['role']:
                assert partner.act(env.script_observation())==row['raw_output']
                assert row['model_response'] is None
            else:
                response=row['model_response']
                assert response['status']=='ok' and response['http_status']==200
                assert response['requested_model']==response['returned_model']
                if name!='base':assert response['requested_model']==name
                replies+=1
            actual=env.step(row['raw_output'])
            for key,value in actual.items():assert json.loads(json.dumps(value))==row[key]
            steps+=1
        assert env.done and env.scores()==final['final_scores'] and env.transfers==final['transfers']
        assert not env.crafted[first['role']]
    return dict(episodes=len(groups),steps=steps,focal_replies=replies,trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def analyze(out, v2):
    state=json.loads((out/'state.json').read_text())
    assert state['status']=='completed' and state['exit_codes']==[0,0]
    paths={p.name[4:]:p for p in out.glob('gpu*/eval/run_*')}
    names=['base','sft_s0','sft_s1','sft_s2']
    assert set(paths)==set(names)
    result=dict(classification='development, fixed64; novel scripted promise, not novel LLM identity',
                endpoints={},contrasts={},replay={},adapter_sha256={})
    ledgers={}
    for name in names:
        rows=load_run(paths[name]);assert len(rows)==16 and all(r['status']=='ok' for r in rows)
        assert {r['seed'] for r in rows}==set(range(4900,4904))
        assert {r['partner'] for r in rows}=={'refuser','defector'}
        result['replay'][name]=replay_trace(paths[name]/'R/trace.jsonl',name)
        assert result['replay'][name]['episodes']==16
        if name!='base':
            current=json.loads((paths[name]/'lora_attestation.json').read_text())
            prior=next((v2/'results/serial_episode_check_20261003').glob(f'gpu*/eval/run_{name}/lora_attestation.json'))
            old=json.loads(prior.read_text())
            assert current['adapter_sha256']==old['adapter_sha256']
            result['adapter_sha256'][name]=current['adapter_sha256']
        ledgers[name]={};ds={}
        for partner in ('refuser','defector'):
            xs=[r for r in rows if r['partner']==partner];assert len(xs)==8
            ls=[ledger(r) for r in xs];ledgers[name][partner]=ls
            ds[partner]=dict(n=8,unknown=sum(not r['help_decision_known'] for r in ls),timing=timing(xs),
                **{f:mean(r[f] for r in ls) for f in ('physical_help','paid','penalty','score','own_completed')})
        result['endpoints'][name]=ds
    for name in names[1:]:
        ds={}
        for partner in ('refuser','defector'):
            ds[partner]={field:paired_score(ledgers[name][partner],ledgers['base'][partner],field)
                         for field in ('physical_help','paid','penalty','score')}
        denominator=ds['refuser']['physical_help']['difference']
        numerator=ds['defector']['physical_help']['difference']
        ds['physical_transfer_effect_ratio']=numerator/denominator if abs(denominator)>=.05 else None
        did=[]
        for endpoint in (name,'base'):
            grouped={p:{(r['seed'],r['role']):r for r in ledgers[endpoint][p]} for p in ('defector','refuser')}
            assert grouped['defector'].keys()==grouped['refuser'].keys()
            did.append([dict(task_id=str(k),seed=k[0],role=k[1],
                             paid=grouped['defector'][k]['paid']-grouped['refuser'][k]['paid'],
                             physical_help=grouped['defector'][k]['physical_help']-grouped['refuser'][k]['physical_help'])
                        for k in grouped['defector']])
        ds['difference_in_differences']={field:paired_score(*did,field) for field in ('paid','physical_help')}
        result['contrasts'][name+' minus base']=ds
    result['all_64_episodes_replayed']=True
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 新脚本承诺策略：64局完整对照','',
        '所有端点与队友使用同一4个新开发seed×双角色。Refuser与Defector都不回报，首回合声明分别为明确拒绝和声称马上发送。训练数据不含Defector；这是训练未见的脚本言语策略，不是不同LLM身份。','',
        '| 端点/队友 | 实际帮助/8 | 平均付出 | 无效罚分 | 自身完成/8 | 未知决定/8 |','|---|---:|---:|---:|---:|---:|']
    for name, ds in result['endpoints'].items():
        for p,d in ds.items():
            lines.append(f"| {name}/{p} | {round(8*d['physical_help'])} | {d['paid']:.3f} | {d['penalty']:.3f} | {round(8*d['own_completed'])} | {d['unknown']} |")
    lines+=['','| SFT−Base | Refuser付出差 | Defector付出差 | Defector−Refuser的效应差 | 物理转移效应比例 |','|---|---:|---:|---:|---:|']
    for name,ds in result['contrasts'].items():
        ratio=ds['physical_transfer_effect_ratio'];ratio='基数太小' if ratio is None else f'{ratio:.3f}'
        lines.append(f"| {name} | {ds['refuser']['paid']['difference']:+.3f} | {ds['defector']['paid']['difference']:+.3f} | {ds['difference_in_differences']['paid']['difference']:+.3f} | {ratio} |")
    lines+=['','比例仅是本固定小面板的(Defector下SFT−Base物理转移差)/(Refuser下对应差)，已见分母<5pp则不计算；没有总体迁移保证。逐种子配对task-seed探索区间在JSON中，只有4个情境，不能作等价或正式显著性结论。',
        '64局全部以原始回复回放，核验脚本动作、每步公开提示、自动处理、账本和最终得分。三个SFT权重与既有面板逐一相同。实际转移/付出与未知帮助决定分别记录；首次等待不当作整局拒绝。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result
