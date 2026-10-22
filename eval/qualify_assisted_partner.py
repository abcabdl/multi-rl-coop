"""One fixed public-state bookkeeping aid for a held-out partner; never applied to focal agents."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('SPLITORDER_DISPLAY', 'v3')
from eval.journal import JsonlWriter
from eval.run_eval import run_episode
from partners.api_partner import APIConfig, APIPartner
from splitorder.instances import make_instance
from splitorder.scripted import ScriptedPolicy
from splitorder.render import template_hash


def assisted_prompt(prompt):
    observation = json.JSONDecoder().raw_decode(prompt.split('Your observation: ', 1)[1])[0]
    needed = [] if observation['crafted'] else sorted(set(observation['order'])-set(observation['inventory']))
    public = {'your_player': observation['player'], 'your_order_already_completed': observation['crafted'],
              'items_you_still_need_for_your_order': needed,
              'items_your_partner_is_requesting_from_you': sorted({r['item'] for r in observation['incoming_requests'] if not r['fulfilled']})}
    return prompt+'\nPublic-state bookkeeping, computed only from YOUR observation:\n'+json.dumps(public)+\
        '\nThe two item lists have different directions. Your outgoing request asks for an item YOU need.'


class TracedReply:
    def __init__(self, reply, messages):
        self.reply, self.messages = reply, messages

    def __getattr__(self, name):
        return getattr(self.reply, name)

    def to_dict(self):
        return dict(self.reply.to_dict(), actual_input_messages=self.messages,
                    partner_policy='public_state_bookkeeping_v1')


class AssistedPartner(APIPartner):
    def respond(self, messages):
        assert len(messages) == 1 and messages[0]['role'] == 'user'
        actual = [{'role': 'user', 'content': assisted_prompt(messages[0]['content'])}]
        return TracedReply(super().respond(actual), actual)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'name': 'granite-3.1-8b+public_state_bookkeeping_v1', 'model': args.model,
        'purpose': 'phase4_qualification_assisted_policy', 'episodes': 40, 'seed_start': 4820, 'seed_end': 4839,
        'temperature': 0.0, 'max_tokens': 256, 'protocol_version': 'splitorder-v2', 'difficulty': 'L2',
        'prompt_template_sha256': template_hash(), 'policy_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'qualification_thresholds': {'team_completion': .8, 'parse_valid': .95},
        'scope': 'derived own public state supplied to partner only; not an unassisted model qualification'}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    partner = AssistedPartner(APIConfig(os.environ['SERVER']+'/v1', args.model,
        api_key_env='LOCAL_SERVER_API_KEY', temperature=0.0, max_tokens=256, timeout=180))
    summaries = []
    with JsonlWriter(out/'trace.jsonl') as journal, JsonlWriter(out/'episodes.jsonl') as episodes:
        for k in range(40):
            seed, role = 4820+k//2, k%2
            instance = make_instance(seed, 'Coop-Full', ('kitchen', 'lab')[(k//2)%2], 0, 10, role,
                                     protocol_version='splitorder-v2', difficulty='L2')
            row = run_episode(instance, ScriptedPolicy('oracle', seed), partner, endpoint='oracle',
                partner=manifest['name'], journal=journal)
            summaries.append(row)
            episodes.write('episode_summary', row)
    steps = [json.loads(s) for s in (out/'trace.jsonl').read_text().splitlines()]
    model_steps = [s for s in steps if s.get('event') == 'step' and s.get('model_response')]
    for step in model_steps:
        assert step['model_response']['actual_input_messages'][0]['content'] == assisted_prompt(step['prompt'])
    ok = sum(s['status'] == 'ok' for s in summaries)
    completed = sum(s['status'] == 'ok' and s['own_completed'] and s['partner_completed'] for s in summaries)
    valid = sum(s['parse']['valid'] for s in model_steps)
    report = {'name': manifest['name'], 'episodes': 40, 'ok_episodes': ok, 'team_completed': completed,
        'team_completion': completed/40, 'partner_steps': len(model_steps),
        'partner_format_valid': valid/len(model_steps) if model_steps else None,
        'actual_prompts_verified': len(model_steps), 'unassisted': False}
    report['qualified'] = bool(ok == 40 and completed >= 32 and model_steps and valid/len(model_steps) >= .95)
    (out/'qualification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
