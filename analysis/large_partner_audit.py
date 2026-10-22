"""Replay the fixed Phi-4 qualification; diagnose without changing parsing or prompts."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

os.environ.setdefault('SPLITORDER_DISPLAY', 'v3')
from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.parse import parse_action
from splitorder.render import render


def main():
    root = Path(__file__).resolve().parents[1]/'results/partner_phi4_awq_20261003'
    manifest = json.loads((root/'qualification/manifest.json').read_text())
    q = json.loads((root/'qualification/qualification.json').read_text())
    path = root/'qualification/trace.jsonl'
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    groups = defaultdict(list)
    for row in rows:
        groups[row['episode_id']].append(row)
    assert len(groups) == q['episodes'] == 40
    counts = Counter(); examples = {}
    for records in groups.values():
        first = records[0]
        env = SplitOrder(make_instance(first['seed'], first['variant'], first['skin'], first['c'], first['b'],
                                      first['role'], protocol_version=first['protocol_version'], difficulty=first['difficulty']))
        assert records[0]['event'] == 'episode_start' and records[-1]['event'] == 'episode_summary'
        for row in records[1:-1]:
            assert row['event'] == 'step'
            assert env.prepare_turn() == row['automatic_before']
            assert render(env.observe()) == row['prompt']
            actual = env.step(row['raw_output'])
            for key, value in actual.items():
                assert json.loads(json.dumps(value)) == row[key], (first['seed'], row['global_step'], key)
            counts['steps_replayed'] += 1
            if not row['model_response']:
                continue
            reply = row['model_response']
            assert reply['status'] == 'ok' and reply['http_status'] == 200
            assert reply['requested_model'] == reply['returned_model'] == manifest['model']
            assert row['actor'] == 1-row['role']
            counts['model_turns'] += 1
            counts['format_valid'] += row['parse']['valid']
            counts['legal_actions'] += row['valid_action']
            counts['finish:'+reply['finish_reason']] += 1
            if not row['parse']['valid']:
                raw = row['raw_output'].strip()
                match = re.match(r'```(?:json)?\s*\n(.*?)\n```(.*)', raw, re.S)
                # Diagnostic count only: extracted JSON is never submitted to the environment.
                if match and match[2].strip() and parse_action(match[1], 'splitorder-v2').valid:
                    counts['invalid_with_valid_fenced_json_and_extra_text'] += 1
                    examples.setdefault('extra_text', dict(episode_id=row['episode_id'], raw_output=raw))
            else:
                obs = json.JSONDecoder().raw_decode(row['prompt'].split('Your observation: ', 1)[1])[0]
                missing = set(obs['order'])-set(obs['inventory']) if not obs['crafted'] else set()
                payload = row['parse']['payload']
                counts['valid_turns_missing_items'] += bool(missing)
                counts['correct_requests_when_missing'] += bool(missing and payload['request'] in missing)
                counts['null_requests_when_missing'] += bool(missing and payload['request'] is None)
        final = records[-1]
        assert env.done and final['status'] == 'ok'
        assert env.scores() == final['final_scores'] and env.transfers == final['transfers']
        assert env.crafted[first['role']] == final['own_completed']
        assert env.crafted[1-first['role']] == final['partner_completed']
        counts['candidate_completed'] += final['partner_completed']
        counts['oracle_completed'] += final['own_completed']
    assert counts['model_turns'] == q['partner_steps'] == 320
    assert counts['format_valid']/counts['model_turns'] == q['partner_format_valid']
    result = dict(qualification=q, counts=counts, examples=examples, all_40_episodes_replayed=True,
                  trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  scope='posthoc description only; original parser, output limit and policy remain fixed')
    (root/'diagnosis.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 固定14B AWQ队友：资格未通过', '',
        f"40/40局执行完整，无传输失败；双方完成{q['team_completed']}/40，低于32/40。格式有效{counts['format_valid']}/320（{q['partner_format_valid']:.1%}），低于95%。候选自己完成{counts['candidate_completed']}/40。", '',
        f"320次回包中{counts['finish:stop']}次正常stop、{counts['finish:length']}次触及长度上限。无效回包中{counts['invalid_with_valid_fenced_json_and_extra_text']}次包含合法的围栏JSON，但后面又附解释文字，原严格解析器因此拒绝；这些回包没有被重新解析后计作成功。",
        f"在可解析且自己缺物的{counts['valid_turns_missing_items']}个回合中，正确请求缺物{counts['correct_requests_when_missing']}次、request为空{counts['null_requests_when_missing']}次。机会计数是回合而非独立局。", '',
        f"40局、{counts['steps_replayed']}步全部以原回复逐步回放，提示、动作、账本与末值一致；320次请求/返回模型名一致。权重文件的固定revision与AWQ Marlin实际后端证据另存，社区量化结果不代表所有14B模型或纯模型大小效应。", '',
        '没有放宽解析器、加长输出预算、调整提示或另选候选。既定64局条件性迁移方案不执行；这次是队友资格失败，不能称为SFT或RL迁移失败。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
