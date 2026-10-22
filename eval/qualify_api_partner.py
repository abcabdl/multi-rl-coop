"""One predeclared dated API partner; bounded20 qualification with no hidden retries."""
from collections import Counter
import argparse
from dataclasses import replace
import datetime
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('SPLITORDER_DISPLAY', 'v3')
from eval.journal import JsonlWriter
from eval.run_eval import run_episode
from partners.api_partner import APIConfig, APIPartner
from splitorder.instances import make_instance
from splitorder.render import template_hash
from splitorder.scripted import ScriptedPolicy

MODEL = 'claude-sonnet-4-5-20250929'  # default (2026-10-04 registration); --model overrides


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class BoundedPartner:
    def __init__(self, policy, max_retries=0, max_calls=160):
        self.policy = policy
        self.calls = self.tokens = self.retries = 0
        self.max_retries, self.max_calls = max_retries, max_calls
        self.deadline = time.monotonic() + 1800

    def respond(self, messages):
        if self.calls >= self.max_calls or self.tokens >= 300000 or time.monotonic() > self.deadline:
            raise RuntimeError('predeclared API budget exhausted; qualification incomplete')
        reply = self.policy.respond(messages)
        self.calls += 1
        # Bounded retries (2026-10-07 registration): only transport errors, HTTP 429 and 5xx, 10 s backoff; logged.
        attempt = 0
        while (attempt < self.max_retries and self.calls < self.max_calls
               and (reply.status == 'transport_error'
                    or (reply.status == 'http_error' and (reply.http_status == 429 or (reply.http_status or 0) >= 500)))):
            attempt += 1
            self.retries += 1
            time.sleep(10)
            reply = self.policy.respond(messages)
            self.calls += 1
        usage = reply.usage or {}
        self.tokens += usage.get('total_tokens', usage.get('prompt_tokens', 0) + usage.get('completion_tokens', 0))
        if self.tokens > 300000:
            return replace(reply, status='response_error', error_type='reported_token_budget_exceeded')
        if reply.status == 'ok' and reply.returned_model != MODEL:
            return replace(reply, status='response_error', error_type='model_identity_mismatch')
        return reply


def main():
    global MODEL
    v2 = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=v2/'results/partner_api_sonnet45_20261004')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--catalog', type=Path, default=v2/'results/api_partner_availability_20261004/models.json')
    parser.add_argument('--max-retries', type=int, default=0)
    parser.add_argument('--max-calls', type=int, default=160)
    args = parser.parse_args()
    MODEL = args.model
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    history = json.loads((v2/'results/phase1_g1_20261001/api-gpt-cap2048/manifest.json').read_text())
    base = os.environ['OPENAI_BASE_URL'].rstrip('/')
    assert base == history['api_base'].rstrip('/')
    assert os.environ.get('OPENAI_API_KEY')
    catalog = args.catalog
    assert MODEL in [m['id'] for m in json.loads(catalog.read_text())['data']]
    state = dict(status='running', started_at=now(), pid=os.getpid(), planned=20, completed=0,
        model=MODEL, base_url=base, credential_env='OPENAI_API_KEY', seed_start=4890, seed_end=4899,
        temperature=0., max_tokens=2048, max_calls=args.max_calls, max_retries=args.max_retries, actual_token_budget=300000,
        max_seconds=1800, final_seeds_used=False, identity_scope='proxy reported, not independently attested',
        catalog_sha256=hashlib.sha256(catalog.read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(v2)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), v2/'reports/P4_API_PARTNER_PRECHECK_20261004.md',
             v2/'eval/run_eval.py', v2/'partners/api_partner.py', *sorted((v2/'splitorder').glob('*.py'))]})
    (out/'registration.json').write_text(json.dumps(state, indent=2)+'\n')
    (out/'state.json').write_text(json.dumps(state, indent=2)+'\n')
    manifest = dict(state, purpose='bounded_api_partner_qualification', protocol_version='splitorder-v2',
                    difficulty='L2', display='v3', unassisted=True, prompt_template_sha256=template_hash(),
                    qualification_thresholds=dict(episodes=20, team_completion=.8, format=.95))
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    policy = BoundedPartner(APIPartner(APIConfig(base, MODEL, api_key_env='OPENAI_API_KEY',
                                                temperature=0., max_tokens=2048, timeout=90)),
                            max_retries=args.max_retries, max_calls=args.max_calls)
    rows = []
    try:
        with JsonlWriter(out/'trace.jsonl') as trace, JsonlWriter(out/'episodes.jsonl') as episodes:
            for k in range(20):
                seed, role = 4890+k//2, k%2
                instance = make_instance(seed, 'Coop-Full', ('kitchen','lab')[(k//2)%2], 0, 10, role,
                                         protocol_version='splitorder-v2', difficulty='L2')
                row = run_episode(instance, ScriptedPolicy('oracle', seed), policy,
                                  endpoint='oracle', partner='llm:'+MODEL, journal=trace)
                episodes.write('episode_summary', row)
                rows.append(row)
                state.update(completed=len(rows), calls=policy.calls, retries=policy.retries,
                             reported_total_tokens=policy.tokens,
                             updated_at=now())
                (out/'state.json').write_text(json.dumps(state, indent=2)+'\n')
                print('completed', len(rows), 'of20; transport', row['status'], flush=True)
                if row['status'] != 'ok':
                    raise RuntimeError('API infrastructure/identity failure; no automatic retry')
        steps = [json.loads(s) for s in (out/'trace.jsonl').read_text().splitlines()]
        turns = [r for r in steps if r['event'] == 'step' and r.get('model_response')]
        valid = sum(r['parse']['valid'] for r in turns)
        both = sum(r['own_completed'] and r['partner_completed'] for r in rows)
        q = dict(model=MODEL, episodes=20, ok_episodes=20, team_completed=both, team_completion=both/20,
                 partner_steps=len(turns), valid_turns=valid, partner_format_valid=valid/len(turns),
                 qualified=both >= 16 and valid/len(turns) >= .95,
                 finish_reasons=dict(Counter(r['model_response']['finish_reason'] for r in turns)),
                 reported_total_tokens=policy.tokens, completion_calls=policy.calls)
        (out/'qualification.json').write_text(json.dumps(q, indent=2)+'\n')
        state.update(status='completed', qualification=q)
    except Exception as exc:
        state.update(status='failed', error_type=type(exc).__name__, completed=len(rows),
                     calls=policy.calls, reported_total_tokens=policy.tokens)
        raise
    finally:
        state['updated_at'] = now()
        (out/'state.json').write_text(json.dumps(state, indent=2)+'\n')


if __name__ == '__main__':
    main()
