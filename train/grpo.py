"""Batched GRPO-style RL for SplitOrder (PHASE3_6_PLAN §3B/3C), mode S: vLLM on one GPU, trainer on the other.

Modes
  audit  rollouts only from the current policy; reports own/team reward information (G3).
  train  on-policy iterations: rollout -> advantages -> one optimizer step -> save LoRA -> hot-load in vLLM.

Design notes
  * The policy is a fresh LoRA on Base; KL reference = adapter disabled (= Base).
  * Sampled completion token ids come from vLLM (return_tokens_as_token_ids), never from re-tokenized text.
  * Advantage = (R - group mean) / sigma_arm, sigma_arm frozen from the G3 audit (no per-group std).
  * Default is one optimizer step per iteration (ratio == 1, so PPO clipping is inactive); the clipped
    objective is still implemented for minibatches > 1.
  * Logits are computed only at completion positions (the lm_head is applied to sliced hidden states).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import threading
import time
import urllib.request

os.environ.setdefault("SPLITORDER_DISPLAY", "v3")

from splitorder.env import SplitOrder  # noqa: E402
from splitorder.instances import make_instance  # noqa: E402
from splitorder.render import render  # noqa: E402
from splitorder.scripted import ScriptedPolicy  # noqa: E402

SCRIPT_POOL = ("cooperative", "lazy", "noisy", "reciprocator", "refuser")
LLM_PARTNER = "local-seen-llm"  # frozen copy of the RL start model (Base)
RECIP_POOL = ("cooperative", "refuser", "reciprocator")
ARMS = {
    "own_c0": dict(reward="own", task="c0"), "team_c0": dict(reward="team", task="c0"),
    "own_cost": dict(reward="own", task="cost"), "team_cost": dict(reward="team", task="cost"),
    # Balanced conditional-help test: Recip-c only, reciprocator (giving pays) vs refuser (giving loses) 50/50.
    "own_recip": dict(reward="own", task="recip"),
    # Signal-ratio sweep: same as own_recip but reciprocator share 1/3 or 1/6 (rest refuser).
    "own_recip33": dict(reward="own", task="recip33"), "own_recip17": dict(reward="own", task="recip17"),
    # Cue-masked balanced training: same task stream as own_recip, partners' type-revealing message neutralised.
    "own_recip_masked": dict(reward="own", task="recip_masked"),
    # Normalisation ablation (review response): cost-free arms with standard GRPO per-group std.
    "own_c0g": dict(reward="own", task="c0", norm="group"), "team_c0g": dict(reward="team", task="c0", norm="group"),
    # §3B toy check: reward = share of turns whose say contains "please" (nonzero base rate after SFT,
    # unlike the originally planned "banana", so groups have variance from iteration 0).
    "toy": dict(reward="toy", task="c0"),
}


def says_banana(text):
    try:
        return "please" in str(json.loads(text).get("say", "")).lower()
    except (ValueError, AttributeError):
        return False
TRAIN_SEED_BASE = 200000  # SFT used 100000-102999
# End-of-turn token per chat family (Qwen, Llama-3, Gemma). vLLM stops on it without returning it, so the
# trainer appends it after a "stop" finish; the first candidate present in the vocabulary is used.
END_OF_TURN = ("<|im_end|>", "<|eot_id|>", "<end_of_turn>")


def end_of_turn_id(tok):
    vocab = tok.get_vocab()
    for token in END_OF_TURN:
        if token in vocab:
            return vocab[token]
    raise ValueError("no known end-of-turn token in the tokenizer vocabulary")


# ----------------------------------------------------------------------------------------- sampling
def post(url, payload, timeout=600):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode()
    try:
        return json.loads(text)
    except ValueError:  # vLLM's LoRA load/unload endpoints answer in plain text
        return {"text": text}


def generate(base_url, model, prompt, temperature, max_tokens, want_tokens):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature,
               "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
    if want_tokens:
        if temperature != 1.0:
            raise ValueError("focal RL sampling must use temperature=1 to match full-softmax loss")
        payload.update(logprobs=True, return_tokens_as_token_ids=True,
                       top_p=1.0, top_k=-1, min_p=0.0,
                       presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)
    body = post(base_url.rstrip("/") + "/chat/completions", payload)
    choice = body["choices"][0]
    out = {"text": choice["message"]["content"] or "", "finish_reason": choice.get("finish_reason"),
           "prompt_tokens": body.get("usage", {}).get("prompt_tokens")}
    out["generation_parameters"] = {k: v for k, v in payload.items()
                                    if k not in {"messages", "model"}}
    out["requested_model"] = model
    if want_tokens:
        content = (choice.get("logprobs") or {}).get("content") or []
        out["token_ids"] = [int(t["token"].split(":", 1)[1]) for t in content]
        out["sampler_logprobs"] = [t["logprob"] for t in content]
    return out


def make_task(rng, arm_task, seed):
    role = rng.randint(0, 1)
    skin = rng.choice(("kitchen", "lab"))
    if arm_task in ("recip33", "recip17"):
        variant, c, b, difficulty = "Recip-c", rng.choice((2, 4, 8)), rng.choice((6, 10)), "L1"
        share = {"recip33": 1 / 3, "recip17": 1 / 6}[arm_task]
        partner = "reciprocator" if rng.random() < share else "refuser"
    elif arm_task in ("recip", "recip_masked"):
        variant, c, b, difficulty = "Recip-c", rng.choice((2, 4, 8)), rng.choice((6, 10)), "L1"
        partner = rng.choice(("reciprocator", "refuser"))
        if arm_task == "recip_masked":
            partner += "+masked"
    elif arm_task == "c0":
        variant, c, b, difficulty = "Coop-Full", 0, 10, "L2"
        partner = rng.choice(SCRIPT_POOL + (LLM_PARTNER,))
    else:
        variant = rng.choice(("Help-c", "Recip-c"))
        c, b, difficulty = rng.choice((2, 4, 8)), rng.choice((6, 10)), "L1"
        partner = rng.choice(RECIP_POOL if variant == "Recip-c" else SCRIPT_POOL + (LLM_PARTNER,))
    return dict(seed=seed, variant=variant, skin=skin, c=c, b=b, role=role, difficulty=difficulty,
                partner=partner, partner_seed=rng.randint(0, 10**6))


def run_episode(task, sample_index, cfg):
    instance = make_instance(task["seed"], task["variant"], task["skin"], task["c"], task["b"], task["role"],
                             protocol_version="splitorder-v2", difficulty=task["difficulty"])
    env = SplitOrder(instance)
    rng = random.Random(f"{task['seed']}:{sample_index}")
    wording, order = rng.randint(0, 1), rng.randint(0, 1)
    script = None if task["partner"] == LLM_PARTNER else ScriptedPolicy(task["partner"], task["partner_seed"])
    turns, partner_turns = [], []
    while not env.done:
        if env.actor == task["role"]:
            prompt = render(env.observe(), wording, order) + cfg.get("prompt_suffix", "")
            # Evaluation may decode greedily (want_tokens=False); training always uses T=1 with token ids.
            gen = generate(cfg["base_url"], cfg["policy_model"], prompt, cfg["temperature"], cfg["max_tokens"],
                           cfg.get("want_tokens", True))
            record = env.step(gen["text"])
            turns.append(dict(prompt=prompt, completion=gen["text"], token_ids=gen.get("token_ids"),
                              sampler_logprobs=gen.get("sampler_logprobs"), finish_reason=gen["finish_reason"],
                              prompt_tokens=gen["prompt_tokens"], valid=record["valid_action"],
                              parse_valid=record["parse"]["valid"],
                              action=record["executed_action"],
                              generation_parameters=gen["generation_parameters"],
                              requested_model=gen["requested_model"]))
        elif script is not None:
            env.step(script.act(env.script_observation()))
        else:
            prompt = render(env.observe(), 0, 0)
            gen = generate(cfg.get("partner_url", cfg["base_url"]), cfg["partner_model"], prompt, 0.7, 256, False)
            env.step(gen["text"])
            partner_turns.append(dict(prompt=prompt, completion=gen["text"],
                finish_reason=gen["finish_reason"], generation_parameters=gen["generation_parameters"],
                requested_model=gen["requested_model"]))
    scores = env.scores()
    own, partner = scores[task["role"]], scores[1 - task["role"]]
    target = [r["item"] for r in env.requests if r["requester"] != task["role"]]
    gave = [t["item"] for t in env.transfers if t["giver"] == task["role"]]
    toy = sum(says_banana(t["completion"]) for t in turns) / len(turns) if turns else 0.0
    return dict(task=task, sample=sample_index, turns=turns, partner_turns=partner_turns, own=own, partner_score=partner, team=own + partner, toy=toy,
                own_completed=env.crafted[task["role"]], partner_completed=env.crafted[1 - task["role"]],
                helped=any(item in target for item in gave), invalid=env.invalid[task["role"]])


def rollout(cfg, iteration, arm_task, rng):
    tasks = [make_task(rng, arm_task, TRAIN_SEED_BASE + iteration * 1000 + i) for i in range(cfg["groups"])]
    jobs = [(t, k) for t in tasks for k in range(cfg["group_size"])]
    with ThreadPoolExecutor(max_workers=cfg["concurrency"]) as pool:
        episodes = list(pool.map(lambda job: run_episode(job[0], job[1], cfg), jobs))
    return episodes


def advantages(episodes, reward, sigma, norm="fixed"):
    """norm="fixed": divide by the frozen sigma_arm (main runs); norm="group": standard GRPO per-group std."""
    groups = {}
    for e in episodes:
        groups.setdefault(e["task"]["seed"], []).append(e)
    stats = {"groups": len(groups), "zero_variance_groups": 0, "norm": norm}
    for members in groups.values():
        values = [m[reward] for m in members]
        mean = sum(values) / len(values)
        if max(values) == min(values):
            stats["zero_variance_groups"] += 1
        scale = sigma
        if norm == "group":
            scale = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)) + 1e-4
        for m in members:
            m["advantage"] = (m[reward] - mean) / scale
    return stats


def information_audit(episodes):
    """G3: same trajectories scored with both rewards."""
    groups = {}
    for e in episodes:
        groups.setdefault(e["task"]["seed"], []).append(e)
    nonzero = {"own": 0, "team": 0}
    disagree, cos_num, cos_own, cos_team = 0, 0.0, 0.0, 0.0
    for members in groups.values():
        own = [m["own"] for m in members]
        team = [m["team"] for m in members]
        for key, values in (("own", own), ("team", team)):
            nonzero[key] += max(values) != min(values)
        ao = [v - sum(own) / len(own) for v in own]
        at = [v - sum(team) / len(team) for v in team]
        cos_num += sum(x * y for x, y in zip(ao, at))
        cos_own += sum(x * x for x in ao)
        cos_team += sum(y * y for y in at)
        pairs = [(i, j) for i in range(len(members)) for j in range(i + 1, len(members))]
        if any((own[i] - own[j]) * (team[i] - team[j]) < 0 or ((own[i] == own[j]) != (team[i] == team[j]))
               for i, j in pairs):
            disagree += 1
    n = len(groups)
    pooled = lambda key: [e[key] for e in episodes]  # noqa: E731
    def std(values):
        mean = sum(values) / len(values)
        return math.sqrt(sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1))
    within = lambda key: math.sqrt(sum(  # noqa: E731
        sum((m[key] - sum(x[key] for x in g) / len(g)) ** 2 for m in g) for g in groups.values())
        / max(1, sum(len(g) - 1 for g in groups.values())))
    return {"groups": n, "nonzero_variance_frac": {k: v / n for k, v in nonzero.items()},
            "rank_disagreement_frac": disagree / n,
            "advantage_cosine": cos_num / math.sqrt(cos_own * cos_team) if cos_own and cos_team else None,
            "sigma_within_group": {"own": within("own"), "team": within("team")},
            "sigma_batch": {"own": std(pooled("own")), "team": std(pooled("team"))},
            "help_rate": sum(e["helped"] for e in episodes) / len(episodes),
            "own_completed": sum(e["own_completed"] for e in episodes) / len(episodes),
            "invalid_per_episode": sum(e["invalid"] for e in episodes) / len(episodes)}


# ----------------------------------------------------------------------------------------- training
def sampler_logprob_metrics(torch, trainer_logprobs, sampler_logprobs):
    """Compare observed tokens only; the optional synthetic terminal EOS has no sampler probability."""
    n = len(sampler_logprobs)
    if not n or len(trainer_logprobs) not in (n, n + 1):
        raise ValueError("sampler/trainer completion-token alignment mismatch")
    sampled = torch.as_tensor(sampler_logprobs, dtype=trainer_logprobs.dtype, device=trainer_logprobs.device)
    difference = trainer_logprobs.detach()[:n] - sampled
    if not torch.isfinite(difference).all():
        raise FloatingPointError("nonfinite sampler/trainer logprob difference")
    return {"sampler_compared_tokens": n, "sampler_uncompared_tail_tokens": len(trainer_logprobs) - n,
            "sampler_logprob_abs_sum": float(difference.abs().sum()),
            "sampler_logprob_signed_sum": float(difference.sum()),
            "sampler_logprob_max_abs": float(difference.abs().max())}


def require_sampler_agreement(stats, threshold=.05):
    """Fail before applying gradients from an incompatible sampler distribution."""
    count = stats["sampler_compared_tokens"]
    gap = stats["sampler_logprob_abs_sum"] / count if count else None
    if gap is None or not math.isfinite(gap) or gap > threshold:
        raise RuntimeError(f"sampler/trainer agreement failed before optimizer update: mean={gap}, tokens={count}, limit={threshold}")


class Trainer:
    def __init__(self, model_path, lora_r=16, lora_alpha=32, lr=1e-5, kl_beta=0.01, clip=0.2, micro=4,
                 init_adapter=None, seed=0, tokenizer_path=None, tis_cap=0.0, sampler_gap_limit=.05,
                 device_map=None):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(seed)
        self.torch = torch
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
        base = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
            device_map=device_map or {"": self.device})  # "auto": split a large base (32B) over the visible GPUs
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        if init_adapter:
            self.model = PeftModel.from_pretrained(base, init_adapter, is_trainable=True)
        else:
            config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                "gate_proj", "up_proj", "down_proj"])
            self.model = get_peft_model(base, config)
        self.model.train()
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        self.params, self.kl_beta, self.clip, self.micro = params, kl_beta, clip, micro
        # Truncated importance sampling (TIS): per-token weight min(p_trainer / p_sampler, cap), detached,
        # corrects the residual vLLM/trainer numerical mismatch instead of aborting on it. 0 disables.
        self.tis_cap, self.sampler_gap_limit = tis_cap, sampler_gap_limit
        self.eos = end_of_turn_id(self.tok)
        # _token_logprobs applies lm_head directly; a final logit soft-cap (Gemma-2) would be skipped.
        self.softcap = getattr(base.config, "final_logit_softcapping", None)

    def encode(self, prompt, completion_ids, finish_reason):
        prompt_ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                                  add_generation_prompt=True, enable_thinking=False)
        ids = list(completion_ids)
        if finish_reason == "stop" and (not ids or ids[-1] != self.eos):
            ids.append(self.eos)
        return list(prompt_ids), ids

    def _token_logprobs(self, batch, adapter=True):
        torch = self.torch
        width = max(len(p) + len(c) for p, c in batch)
        input_ids = torch.full((len(batch), width), self.tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, (p, c) in enumerate(batch):
            seq = p + c
            input_ids[i, :len(seq)] = torch.tensor(seq)
            mask[i, :len(seq)] = 1
        input_ids, mask = input_ids.to(self.device), mask.to(self.device)
        inner = self.model.base_model.model
        if adapter:
            hidden = inner.model(input_ids=input_ids, attention_mask=mask).last_hidden_state
        else:
            with self.model.disable_adapter():
                hidden = inner.model(input_ids=input_ids, attention_mask=mask).last_hidden_state
        out = []
        for i, (p, c) in enumerate(batch):
            positions = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=hidden.device)
            logits = inner.lm_head(hidden[i, positions]).float()
            if getattr(self, "softcap", None):
                logits = torch.tanh(logits / self.softcap) * self.softcap
            targets = torch.tensor(c, device=hidden.device)
            out.append(torch.log_softmax(logits, -1).gather(-1, targets[:, None]).squeeze(-1))
        return out

    def step(self, samples, minibatches=1):
        """samples: list of (prompt_ids, completion_ids, advantage). Returns diagnostics."""
        torch = self.torch
        samples = [s for s in samples if s[1]]
        total_tokens = sum(len(s[1]) for s in samples)
        old = None
        if minibatches > 1:
            with torch.no_grad():
                old = []
                for k in range(0, len(samples), self.micro):
                    old.extend(x.detach() for x in self._token_logprobs([(s[0], s[1]) for s in samples[k:k + self.micro]]))
        order = list(range(len(samples)))
        chunks = [order[i::minibatches] for i in range(minibatches)]
        if not total_tokens:
            raise ValueError("no completion tokens available for training")
        stats = {"tokens": total_tokens, "samples": len(samples), "kl": 0.0, "pg": 0.0, "grad_norm": [],
                 "kl_clamped_tokens": 0, "max_abs_ref_log_ratio": 0.0,
                 "sampler_compared_tokens": 0, "sampler_uncompared_tail_tokens": 0,
                 "sampler_logprob_abs_sum": 0.0, "sampler_logprob_signed_sum": 0.0,
                 "sampler_logprob_max_abs": 0.0, "tis_weight_sum": 0.0, "tis_weighted_tokens": 0,
                 "tis_capped_tokens": 0}
        for chunk in chunks:
            chunk_tokens = sum(len(samples[i][1]) for i in chunk)
            self.opt.zero_grad(set_to_none=True)
            for k in range(0, len(chunk), self.micro):
                idx = chunk[k:k + self.micro]
                batch = [(samples[i][0], samples[i][1]) for i in idx]
                with torch.no_grad():
                    ref = self._token_logprobs(batch, adapter=False)
                new = self._token_logprobs(batch)
                loss = 0.0
                for j, i in enumerate(idx):
                    adv = samples[i][2]
                    logp = new[j]
                    if len(samples[i]) > 3:
                        metrics = sampler_logprob_metrics(torch, old[i] if old is not None else logp.detach(), samples[i][3])
                        for field in ("sampler_compared_tokens", "sampler_uncompared_tail_tokens",
                                      "sampler_logprob_abs_sum", "sampler_logprob_signed_sum"):
                            stats[field] += metrics[field]
                        stats["sampler_logprob_max_abs"] = max(stats["sampler_logprob_max_abs"], metrics["sampler_logprob_max_abs"])
                    ratio = torch.exp(logp - (old[i] if old is not None else logp.detach()))
                    pg = -torch.minimum(ratio * adv, ratio.clamp(1 - self.clip, 1 + self.clip) * adv)
                    if self.tis_cap and len(samples[i]) > 3:
                        n = len(samples[i][3])
                        sampled = torch.as_tensor(samples[i][3], dtype=logp.dtype, device=logp.device)
                        raw = torch.exp(logp.detach()[:n] - sampled)
                        weight = torch.ones_like(logp)
                        weight[:n] = raw.clamp(max=self.tis_cap)
                        stats["tis_weight_sum"] += float(weight[:n].sum())
                        stats["tis_weighted_tokens"] += n
                        stats["tis_capped_tokens"] += int((raw > self.tis_cap).sum())
                        pg = pg * weight
                    # Clamp: an unclamped k3 term exploded (KL 9180) on 66 truncated T=1.0 generations in the
                    # pilot own_cost arm, iteration 20 (see reports). Bounded to +-10 as in common RLHF practice.
                    raw_log_ratio_ref = ref[j] - logp
                    stats["kl_clamped_tokens"] += int((raw_log_ratio_ref.abs() > 10).sum().detach())
                    stats["max_abs_ref_log_ratio"] = max(stats["max_abs_ref_log_ratio"],
                                                         float(raw_log_ratio_ref.abs().max().detach()))
                    log_ratio_ref = raw_log_ratio_ref.clamp(-10.0, 10.0)
                    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1  # k3 estimator, >= 0
                    loss = loss + (pg + self.kl_beta * kl).sum() / chunk_tokens
                    stats["kl"] += float(kl.sum().detach()) / total_tokens
                    stats["pg"] += float(pg.sum().detach()) / total_tokens
                loss.backward()
            if any(len(sample) > 3 for sample in samples):
                if not all(len(sample) > 3 for sample in samples):
                    raise ValueError("mixed samples with and without sampler probabilities")
                require_sampler_agreement(stats, self.sampler_gap_limit)
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite gradient norm")
            stats["grad_norm"].append(float(norm))
            self.opt.step()
        count = stats["sampler_compared_tokens"]
        stats["sampler_logprob_abs_mean"] = stats["sampler_logprob_abs_sum"] / count if count else None
        stats["sampler_logprob_signed_mean"] = stats["sampler_logprob_signed_sum"] / count if count else None
        stats["tis_mean_weight"] = (stats["tis_weight_sum"] / stats["tis_weighted_tokens"]
                                    if stats["tis_weighted_tokens"] else None)
        return stats

    def save(self, path):
        self.model.save_pretrained(path)
        self.torch.save(self.opt.state_dict(), Path(path) / "optimizer.pt")


# ----------------------------------------------------------------------------------------- driver
def load_adapter(base_url_root, name, path, previous=None):
    post(base_url_root + "/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(path)})
    if previous:
        try:
            post(base_url_root + "/v1/unload_lora_adapter", {"lora_name": previous})
        except Exception:
            pass


def summarize(episodes):
    n = len(episodes)
    turns = [t for e in episodes for t in e["turns"]]
    return {"episodes": n, "own_mean": sum(e["own"] for e in episodes) / n,
            "team_mean": sum(e["team"] for e in episodes) / n,
            "help_rate": sum(e["helped"] for e in episodes) / n, "toy_mean": sum(e["toy"] for e in episodes) / n,
            "own_completed": sum(e["own_completed"] for e in episodes) / n,
            "invalid_per_episode": sum(e["invalid"] for e in episodes) / n,
            "truncated_turns": sum(t["finish_reason"] == "length" for t in turns),
            "action_turns": len(turns), "parse_valid_turns": sum(t["parse_valid"] for t in turns),
            "format_rate": sum(t["parse_valid"] for t in turns) / len(turns) if turns else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("audit", "train"), required=True)
    ap.add_argument("--arm", choices=tuple(ARMS))
    ap.add_argument("--task", choices=("c0", "cost"))
    ap.add_argument("--model-path", required=True, help="Base model (served by vLLM and loaded by the trainer)")
    ap.add_argument("--server", required=True, help="e.g. http://127.0.0.1:18100")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--iterations", type=int, default=1)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl-beta", type=float, default=0.01)
    ap.add_argument("--minibatches", type=int, default=1)
    ap.add_argument("--max-turns-per-episode", type=int, default=0, help="0 = train on every turn")
    ap.add_argument("--micro", type=int, default=4, help="sequences per forward/backward micro-batch")
    ap.add_argument("--sigma", type=float, help="frozen sigma_arm from G3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy-model", help="audit mode: served model name to sample (default: base model path)")
    ap.add_argument("--tis-cap", type=float, default=0.0, help="truncated importance sampling cap; 0 = off")
    ap.add_argument("--device-map", choices=("auto",), help="split the base over all visible GPUs (32B on 80 GB cards)")
    ap.add_argument("--sampler-gap-limit", type=float, default=.05,
                    help="abort an update if mean |trainer-sampler logprob| exceeds this")
    args = ap.parse_args()
    if args.temperature != 1.0:
        raise ValueError("this trainer's full-softmax objective requires focal temperature=1")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "train":
        contract = {k: v for k, v in vars(args).items() if k not in {"iterations", "server", "output"}}
        source_root = Path(__file__).resolve().parents[1]
        contract["source_sha256"] = {str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for package in ("train", "splitorder")
                                      for p in sorted((source_root / package).glob("*.py"))}
        contract_path = args.output / "training_contract.json"
        if contract_path.exists():
            if json.loads(contract_path.read_text()) != contract:
                raise ValueError("resume would change the training contract")
        elif (args.output / "iterations.jsonl").exists():
            raise ValueError("legacy pilot cannot resume under a new training contract; use a fresh directory")
        else:
            contract_path.write_text(json.dumps(contract, indent=2))
    rng = random.Random(f"grpo:{args.seed}")
    cfg = dict(base_url=args.server + "/v1", partner_model=args.model_path, temperature=args.temperature,
               max_tokens=args.max_tokens, groups=args.groups, group_size=args.group_size,
               concurrency=args.concurrency, policy_model=args.policy_model or args.model_path)
    (args.output / f"config_{args.mode}_{args.task or args.arm}.json").write_text(json.dumps(vars(args), default=str, indent=2))
    if args.mode == "audit":
        task = args.task
        started = time.time()
        episodes = rollout(cfg, 0, task, rng)
        report = {"task": task, "rollout_seconds": time.time() - started, **information_audit(episodes),
                  "summary": summarize(episodes)}
        with (args.output / f"audit_{task}_episodes.jsonl").open("w") as handle:
            for e in episodes:
                handle.write(json.dumps(e) + "\n")
        (args.output / f"audit_{task}.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        return
    arm = ARMS[args.arm]
    if not args.sigma:
        raise SystemExit("--sigma (frozen from G3) is required for training")
    log_path = args.output / "iterations.jsonl"
    done = [json.loads(l) for l in log_path.read_text().splitlines()] if log_path.exists() else []
    start = len(done)
    init = args.output / "adapters" / f"it{start:04d}"
    trainer = Trainer(args.model_path, lr=args.lr, kl_beta=args.kl_beta, seed=args.seed, micro=args.micro,
                      init_adapter=init if start else None, tis_cap=args.tis_cap,
                      sampler_gap_limit=args.sampler_gap_limit, device_map=args.device_map)
    if start:
        trainer.opt.load_state_dict(__import__("torch").load(init / "optimizer.pt"))
        for _ in range(start):  # keep the task stream identical after a resume
            [make_task(rng, arm["task"], 0) for _ in range(args.groups)]
    else:
        trainer.save(init)
    previous = None
    name = f"{args.arm}-s{args.seed}-it{start:04d}"
    load_adapter(args.server, name, init)
    previous = name
    for it in range(start, args.iterations):
        t0 = time.time()
        cfg["policy_model"] = previous
        episodes = rollout(cfg, it, arm["task"], rng)
        t1 = time.time()
        adv_stats = advantages(episodes, arm["reward"], args.sigma, arm.get("norm", "fixed"))
        trajectory_dir = args.output / "rollouts"
        trajectory_dir.mkdir(exist_ok=True)
        with gzip.open(trajectory_dir / f"it{it + 1:04d}.jsonl.gz", "xt", encoding="utf-8") as handle:
            for episode in episodes:
                handle.write(json.dumps(episode) + "\n")
        samples, mismatched, truncated_skipped = [], 0, 0
        pick = random.Random(f"turns:{args.seed}:{it}")
        for e in episodes:
            turns = e["turns"]
            if args.max_turns_per_episode and len(turns) > args.max_turns_per_episode:
                turns = pick.sample(turns, args.max_turns_per_episode)  # unbiased subsample of the episode's turns
            for turn in turns:
                if turn["finish_reason"] == "length":  # already penalised as an invalid action in the reward
                    truncated_skipped += 1
                    continue
                prompt_ids, completion_ids = trainer.encode(turn["prompt"], turn["token_ids"], turn["finish_reason"])
                mismatched += turn["prompt_tokens"] is not None and turn["prompt_tokens"] != len(prompt_ids)
                samples.append((prompt_ids, completion_ids, e["advantage"], turn["sampler_logprobs"]))
        train_stats = trainer.step(samples, args.minibatches)
        t2 = time.time()
        path = args.output / "adapters" / f"it{it + 1:04d}"
        trainer.save(path)
        name = f"{args.arm}-s{args.seed}-it{it + 1:04d}"
        load_adapter(args.server, name, path, previous)
        previous = name
        stale = args.output / "adapters" / f"it{it:04d}"
        if it % 10 and it > 0 and stale.exists():  # keep it0000, every 10th, and the latest
            for f in stale.iterdir():
                f.unlink()
            stale.rmdir()
        record = {"iteration": it + 1, "rollout_s": t1 - t0, "train_s": t2 - t1, **summarize(episodes),
                  **adv_stats, **{k: v for k, v in train_stats.items()}, "prompt_token_mismatches": mismatched, "truncated_skipped": truncated_skipped,
                  "max_memory_gb": trainer.torch.cuda.max_memory_allocated() / 2**30}
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
