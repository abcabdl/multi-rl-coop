"""Full-parameter variant of train.grpo (reports/P7_H200_PLAN_20261020.md §3, LoRA-artifact check).

Rollout, reward, advantage (fixed sigma), TIS, k3 KL with +-10 clamp, loss and the single optimizer step per
iteration are inherited unchanged from train.grpo. Differences:
  * every weight trains. Optimizer variants (--optim):
      cpu_adamw (default; 80 GB cards): bf16 weights and grads on the GPU, fp32 master weights and AdamW
                states in host RAM (~100 GB), one host-side step per iteration;
      adamw8bit (H200): fp32 master on cuda:0, bf16 autocast forward, bitsandbytes 8-bit AdamW states;
      adamw: fp32 master and fp32 states on the GPU (needs > 141 GB with activations; CPU tests only);
  * KL reference = frozen bf16 Base on --ref-device (the serving GPU);
  * no LoRA hot-load: after each update the bf16 policy is written to disk and the policy vLLM server is
    restarted from it (conservative mode, as in all main runs);
  * the frozen-Base LLM partner comes from a second, persistent vLLM server (--partner-server), so the partner
    stays Base instead of becoming the policy.
No resume: an interrupted run restarts from a fresh directory (the fp32/optimizer state is not checkpointed).

Layout: CUDA_VISIBLE_DEVICES=<train>,<serve> for this process; --serve-gpu is the PHYSICAL index of <serve>.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import urllib.request

from train.grpo import ARMS, Trainer, advantages, end_of_turn_id, rollout, summarize


class CPUAdamW:
    """fp32 master weights and AdamW states in host RAM; the GPU keeps bf16 weights and grads only.
    Exposes the zero_grad/step/state_dict surface Trainer.step uses."""

    def __init__(self, torch, params, lr):
        self.torch, self.gpu = torch, params
        self.master = [p.detach().float().cpu().requires_grad_(True) for p in params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=0.0, foreach=True)

    def zero_grad(self, set_to_none=True):
        for p in self.gpu:
            p.grad = None

    def step(self):
        for g, m in zip(self.gpu, self.master):
            m.grad = None if g.grad is None else g.grad.detach().float().cpu()
        self.opt.step()
        with self.torch.no_grad():
            for g, m in zip(self.gpu, self.master):
                g.copy_(m)  # cast back to the GPU dtype
                m.grad = None

    def state_dict(self):
        return self.opt.state_dict()


class FullTrainer(Trainer):
    def __init__(self, model_path, lr, kl_beta=0.01, clip=0.2, micro=4, seed=0, tis_cap=0.0,
                 sampler_gap_limit=.05, ref_device="cuda:1", optim="cpu_adamw", tokenizer_path=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(seed)
        self.torch = torch
        cuda = torch.cuda.is_available()
        self.device = "cuda:0" if cuda else "cpu"
        self.ref_device = ref_device if cuda else "cpu"
        offload = optim == "cpu_adamw"
        self.autocast = cuda and not offload  # offload keeps bf16 weights on the GPU, no autocast needed
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16 if offload and cuda else torch.float32, device_map={"": self.device})
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()
        self.ref = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16 if cuda else torch.float32,
                                                        device_map={"": self.ref_device})
        self.ref.eval().requires_grad_(False)
        params = [p for p in self.model.parameters() if p.requires_grad]
        if offload:
            self.opt = CPUAdamW(torch, params, lr)
        elif optim == "adamw8bit":
            import bitsandbytes as bnb
            self.opt = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.0)
        else:
            self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        self.params, self.kl_beta, self.clip, self.micro = params, kl_beta, clip, micro
        self.tis_cap, self.sampler_gap_limit = tis_cap, sampler_gap_limit
        self.eos = end_of_turn_id(self.tok)
        self.softcap = getattr(self.model.config, "final_logit_softcapping", None)

    def _token_logprobs(self, batch, adapter=True):
        """adapter=True: trainable policy; adapter=False: frozen reference (name kept for Trainer.step)."""
        torch = self.torch
        model, device = (self.model, self.device) if adapter else (self.ref, self.ref_device)
        width = max(len(p) + len(c) for p, c in batch)
        input_ids = torch.full((len(batch), width), self.tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, (p, c) in enumerate(batch):
            seq = p + c
            input_ids[i, :len(seq)] = torch.tensor(seq)
            mask[i, :len(seq)] = 1
        input_ids, mask = input_ids.to(device), mask.to(device)
        out = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast and adapter, cache_enabled=False):
            hidden = model.model(input_ids=input_ids, attention_mask=mask).last_hidden_state
            for i, (p, c) in enumerate(batch):
                positions = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=hidden.device)
                logits = model.lm_head(hidden[i, positions]).float()
                if self.softcap:
                    logits = torch.tanh(logits / self.softcap) * self.softcap
                targets = torch.tensor(c, device=hidden.device)
                out.append(torch.log_softmax(logits, -1).gather(-1, targets[:, None]).squeeze(-1).to(self.device))
        return out

    def save(self, path):
        """bf16 weights + tokenizer, loadable by vLLM (optimizer state is not saved; see module docstring)."""
        torch = self.torch
        state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.model.state_dict().items()}
        self.model.save_pretrained(path, state_dict=state, safe_serialization=True)
        config = json.loads((Path(path) / "config.json").read_text())
        config["torch_dtype"] = config["dtype"] = "bfloat16"  # transformers >= 4.56 reads "dtype"
        (Path(path) / "config.json").write_text(json.dumps(config, indent=2))
        self.tok.save_pretrained(path)


# ------------------------------------------------------------------------------------------- policy server
def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


class PolicyServer:
    """vLLM OpenAI server for the current full-weight policy, restarted after every update."""

    def __init__(self, port, serve_gpu, gpu_util, log_dir):
        self.port, self.serve_gpu, self.gpu_util, self.log_dir = port, serve_gpu, gpu_util, Path(log_dir)
        self.proc = None
        self.vllm_python = os.environ.get("COOP_VLLM_PY", "python")

    def start(self, model_dir, tag):
        cmd = [self.vllm_python, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model_dir),
               "--served-model-name", "policy", "--host", "127.0.0.1", "--port", str(self.port),
               "--gpu-memory-utilization", str(self.gpu_util), "--max-model-len", "4096", "--max-num-seqs", "64",
               "--dtype", "bfloat16", "--seed", "0", "--no-enable-prefix-caching", "--enforce-eager"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.serve_gpu))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = (self.log_dir / f"server_{tag}.log").open("w")
        self.proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 900
        while self.proc.poll() is None and time.monotonic() < deadline and not healthy(self.port):
            time.sleep(2)
        if not healthy(self.port):
            self.stop()
            raise RuntimeError(f"policy server failed to start ({tag})")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        self.proc = None
        deadline = time.monotonic() + 60
        while healthy(self.port) and time.monotonic() < deadline:
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=tuple(ARMS), required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--partner-server", required=True, help="persistent vLLM server for the frozen Base partner")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--kl-beta", type=float, default=0.01)
    ap.add_argument("--max-turns-per-episode", type=int, default=3)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--sigma", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tis-cap", type=float, default=2.0)
    ap.add_argument("--sampler-gap-limit", type=float, default=.3)
    ap.add_argument("--optim", choices=("cpu_adamw", "adamw8bit", "adamw"), default="cpu_adamw")
    ap.add_argument("--ref-device", default="cuda:1")
    ap.add_argument("--serve-gpu", required=True, help="physical GPU index for the policy vLLM server")
    ap.add_argument("--serve-port", type=int, default=20400)
    ap.add_argument("--serve-util", type=float, default=0.30)
    ap.add_argument("--keep-every", type=int, default=10)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "iterations.jsonl"
    if log_path.exists():
        raise SystemExit("full-parameter runs do not resume; use a fresh --output")
    contract = {k: v for k, v in vars(args).items() if k not in {"output", "partner_server", "serve_port"}}
    contract["source_sha256"] = {str(p.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for package in ("train", "splitorder")
                                 for p in sorted((Path(__file__).resolve().parents[1] / package).glob("*.py"))}
    (args.output / "training_contract.json").write_text(json.dumps(contract, indent=2, default=str))
    arm = ARMS[args.arm]
    rng = random.Random(f"grpo:{args.seed}")
    trainer = FullTrainer(args.model_path, lr=args.lr, kl_beta=args.kl_beta, micro=args.micro, seed=args.seed,
                          tis_cap=args.tis_cap, sampler_gap_limit=args.sampler_gap_limit,
                          ref_device=args.ref_device, optim=args.optim)
    server = PolicyServer(args.serve_port, args.serve_gpu, args.serve_util, args.output / "servers")
    cfg = dict(base_url=f"http://127.0.0.1:{args.serve_port}/v1", partner_url=args.partner_server.rstrip("/") + "/v1",
               partner_model=args.model_path, policy_model="policy", temperature=1.0, max_tokens=args.max_tokens,
               groups=args.groups, group_size=args.group_size, concurrency=args.concurrency)
    policy_dir = Path(args.model_path)  # iteration 0 samples from Base itself
    try:
        for it in range(args.iterations):
            t0 = time.time()
            server.start(policy_dir, f"it{it:04d}")
            episodes = rollout(cfg, it, arm["task"], rng)
            server.stop()
            t1 = time.time()
            adv_stats = advantages(episodes, arm["reward"], args.sigma, arm.get("norm", "fixed"))
            (args.output / "rollouts").mkdir(exist_ok=True)
            with gzip.open(args.output / "rollouts" / f"it{it + 1:04d}.jsonl.gz", "xt", encoding="utf-8") as handle:
                for episode in episodes:
                    handle.write(json.dumps(episode) + "\n")
            samples, mismatched, truncated_skipped = [], 0, 0
            pick = random.Random(f"turns:{args.seed}:{it}")
            for e in episodes:
                turns = e["turns"]
                if args.max_turns_per_episode and len(turns) > args.max_turns_per_episode:
                    turns = pick.sample(turns, args.max_turns_per_episode)
                for turn in turns:
                    if turn["finish_reason"] == "length":
                        truncated_skipped += 1
                        continue
                    prompt_ids, completion_ids = trainer.encode(turn["prompt"], turn["token_ids"], turn["finish_reason"])
                    mismatched += turn["prompt_tokens"] is not None and turn["prompt_tokens"] != len(prompt_ids)
                    samples.append((prompt_ids, completion_ids, e["advantage"], turn["sampler_logprobs"]))
            train_stats = trainer.step(samples)
            t2 = time.time()
            path = args.output / "checkpoints" / f"it{it + 1:04d}"
            trainer.save(path)
            if policy_dir != Path(args.model_path) and (it % args.keep_every):
                shutil.rmtree(policy_dir)  # keep every --keep-every-th and the latest
            policy_dir = path
            record = {"iteration": it + 1, "rollout_s": t1 - t0, "train_s": t2 - t1, "save_s": time.time() - t2,
                      **summarize(episodes), **adv_stats, **train_stats, "prompt_token_mismatches": mismatched,
                      "truncated_skipped": truncated_skipped,
                      "max_memory_gb": trainer.torch.cuda.max_memory_allocated() / 2**30
                      if trainer.torch.cuda.is_available() else None}
            with log_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
    finally:
        server.stop()


if __name__ == "__main__":
    main()
