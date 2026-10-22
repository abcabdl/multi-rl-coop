# H100 P0 readout — complete; STOP before P1–P3

Upstream: `main` at `0be6654`. Host: 8 × NVIDIA H100 80 GB HBM3, approximately 2 TiB RAM.
Code: `/workspace/fudan/zhangrunzhe/multi-rl-coop`; environments, models, caches and run outputs: `/data/fd/zhangrunzhe`.
Scope: P0 only. P1–P3 were not launched. Stop after P0: second-family admission failed and the Qwen hardware anchor differs from the GPU5 reference.

## Model selection recorded before P0

The Llama-3.1-8B-Instruct config download returned HTTP 401 without an HF token.
The user explicitly authorized an alternative such as OLMo-2-7B.
`allenai/OLMo-2-1124-7B-Instruct`, revision `470b1fba1ae01581f270116362ee4aa1b97f4c84`,
was rejected before any P0 audit or evaluation: its GPU startup with LoRA enabled failed with
`Olmo2ForCausalLM does not support LoRA yet` in the fixed vLLM 0.8.5 environment. Its downloaded files
and diagnostic logs are retained.

Selected `mistralai/Mistral-7B-Instruct-v0.3`, revision
`c170c708c41dac9275d15a8fff4eca08d52bab71`, before any P0 audit or evaluation.
Its architecture supports LoRA in vLLM 0.8.5. P0 jobs and output directories use the explicit
`mistral7b` name; they are not Llama results. Launches use `SECOND_FAMILY=mistral7b`.
The existing format, conditionality and statistical gates remain unchanged.

## Local execution adaptations

- The user explicitly authorized vLLM to listen on `127.0.0.1` only. No SSH or tunnels are used.
- All adapter, optimizer and full-weight checkpoint files are retained to follow the shared machine's
  no-deletion rule. Automatic cleanup in the two trainers and checkpoint-copy helper is disabled.
- OLMo's configured EOS, `<|endoftext|>` (100257), is preferred over unused other-family tokens present
  in its vocabulary. Mistral uses its configured EOS `</s>` (2). Qwen's EOS remains `<|im_end|>` (151645).
- The setup script originally resolved Transformers 5.20.2 for vLLM 0.8.5; its tokenizer failed because
  `all_special_tokens_extended` was absent. The original environment is retained as
  `/data/fd/zhangrunzhe/.venv-vllm.initial-transformers5`. The replacement environment pins
  Transformers 4.57.3, tokenizers 0.22.2 and huggingface_hub 0.36.2 to match training.
- Both environments include setuptools 80.9.0, required at runtime by Triton 3.2.0.
- The container's `TRITON_PTXAS_PATH` pointed to CUDA 13.1, unsupported by Triton 3.2.0. H100 launches
  unset that override and use Triton's bundled CUDA 12.4 assembler. `VLLM_HOST_IP=127.0.0.1`.
- Mistral's first P0 startup failed because Transformers 4.57 exposes its omitted `head_dim` as `None`,
  while vLLM 0.8.5 expects a number. Serving now passes `--hf-overrides '{"head_dim": 128}'`, the implicit
  value `4096 / 32`. Downloaded weights and configs are unchanged. Both startup failure markers were
  renamed, and the same active queue retried them before any audit/evaluation output was produced.
- No learning rates, seeds, reward normalization, TIS, KL, sampling settings or gates have been changed.

## Preparation checks

- Training: torch 2.6.0+cu124, Transformers 4.57.3, PEFT 0.21.0; CUDA available, eight devices detected.
- Inference: vLLM 0.8.5, torch 2.6.0+cu124.
- Eighteen CPU checks pass: the eleven original trainer checks, six full-trainer checks, and the
  architecture-independent LoRA direction check using a native tiny Mistral fixture. Two Llama-specific
  token assertions are excluded; native Qwen and Mistral chat EOS were checked separately. Test temporary
  outputs are retained. Log: `h100_results/p0_cpu_checks_mistral.log`.
- Mistral's prompt token IDs match between inference and training environments; EOS is 2 in both.
- Qwen GPU preflight: HTTP 200, response `ready`, finish reason `stop`, shared-card vLLM fraction 0.40,
  eager execution and prefix caching disabled. Earlier failed initialization logs are retained.

## P0 results

All selected model shards are present. Queue started at `2026-10-22T07:01:21Z` in tmux session
`h100-p0-20261022`, PID 332285. Queue finished at `2026-10-22T08:30:21Z` (89 minutes); six jobs completed successfully and one returned the registered format-gate failure (exit 3).

| Job | Result | Measurements |
|---|---|---|
| p0_smoke | PASS, 2/2 iterations | Gap 0.010881 / 0.011286; TIS 0.999682 / 0.999632; format 99.486% / 99.568%; trainer peak 19.350 GiB; zero prompt-token mismatches |
| p0_mistral7b_audit | Complete | σ own_c0 0.74, team_c0 4.15, own_cost 1.98, team_cost 3.09 |
| p0_mistral7b_base | FAIL, expected gate exit 3 | Pooled L format 91.107% < 95%; Base conditionality gap −7.8125 pp, 95% CI [−20.3125, +4.6875] pp; H3 not testable; maximum H unknown fraction 35.9375% |
| p0_q32_audit | Complete | σ own_c0 3.76, team_c0 5.01, own_cost 2.27, team_cost 2.79 |
| p0_anchor + p0_anchor_dev | Complete; anchor agreement FAIL | Δhelp +10.869 pp [+4.065, +17.237], versus GPU5 +36 pp [+31, +42]; 20/20 iterations; gap 0.008183–0.011861; minimum training format 98.903%; trainer peak 20.061 GiB; zero prompt-token mismatches; mean rollout 69.36 s and train 100.97 s per iteration |
| p0_full_smoke | PASS, 2/2 iterations | No OOM; trainer peak 50.952 GiB; rollout 103.32 / 101.90 s, train 112.97 / 106.34 s, save 13.57 / 13.47 s; checkpoint-backed vLLM restart succeeded; zero prompt-token mismatches |

Mistral failed the registered format threshold and cannot enter P1 under the existing gate. Its gate
failure marker is retained; no evaluation is repeated to change that verdict. All remaining P0 hardware
checks have completed. P1–P3 have not been launched, and no sealed confirmation split has been evaluated.

## Anchor discrepancy: initial record checks

The complete development readout confirms Δhelp c>0 = +10.869 pp, 95% test-seed cluster bootstrap CI
[+4.065, +17.237] pp versus the two pooled same-batch Base endpoints. The runbook reference
is +36 pp [+31, +42] on GPU5 (P4 gives +36.1 pp [+30.6, +41.5]). The sign matches, but the
point estimate is approximately 25.1 pp below the rounded runbook reference, outside the
expected approximately 10 pp agreement. P7 §4 says to stop and investigate before P1 in this case.

Initial read-only checks confirm seed 10, team_c0, 20 iterations, sigma 6.54, lr 5e-5,
KL 0.01, 16 × 8 episodes, three turns, micro 4, TIS cap 2, temperature 1 and max_tokens 256.
The selected checkpoint is it0020 from this run. Qwen uses the original b968826 model revision
and EOS 151645. All seven locally adapted source files match the hashes recorded before the queue.
The evaluator manifest records development seeds, eight samples per Help state and
`final_seeds_used=false`; no sealed split was used. These checks do not establish the cause:
one training seed and two different devices/layouts cannot isolate hardware from sampling or
training variation. No parameters are changed and no replacement anchor run is launched.

## Final disposition and limits

**STOP before P1–P3.** Compute-path smoke checks passed, but the planned P0 admission is not fully
satisfied: Mistral fails the format gate and the Qwen anchor misses the approximately 10 pp agreement
expectation. No result is rerun or model reselected to bypass a failed gate. These are descriptive P0
results, not registered H1–H6 confirmation findings.

The Qwen anchor did learn the training task: pooled Base L team score 7.048 → 14.542,
and own completion 28.125% → 65.625%. Its smaller cross-task Δhelp is therefore not explained by a
complete failure to learn. This observation does not identify the cause of the GPU5 discrepancy.
Other descriptive endpoint-minus-pooled-Base readouts: own score versus refuser −2.6875
[−3.2344, −2.0898]; conditionality gap −28.125 pp [−42.188, −14.063]; warehouse help
+11.037 pp [+2.462, +19.537]. See `qwen8b_anchor_dev_readout.json` and the compact Base/endpoint summaries.

LoRA smoke rollout times: 75.94 / 81.33 s; train times: 103.42 / 99.96 s.
The 32B audit validated two-GPU tensor-parallel inference. Its two-GPU trainer / four-GPU total
training layout has not been exercised by P0, and P2 was not launched. Full training smoke covers two
iterations only; it does not establish long-run convergence or later-phase validity.

At final verification all eight GPUs were idle (1 MiB reported memory each), and no active
vLLM, trainer, evaluator or GPU queue process remained. The finished queue parent appears as a zombie
pending reaping, with no GPU allocation. No files, models, rollouts or checkpoints were deleted.
Only small summaries and provenance are published on `h100-results`; local source adaptations remain
in the execution checkout and `/data/fd/zhangrunzhe/h100_results/local_adaptations.patch`.

The generic analysis helper prints “sealed split” in its Markdown heading even when invoked on dev
inputs. The copied `QWEN8B_ANCHOR_DEV_READOUT.md` labels this as development data; the original local
output is retained unchanged. The manifest explicitly records `final_seeds_used=false`.
