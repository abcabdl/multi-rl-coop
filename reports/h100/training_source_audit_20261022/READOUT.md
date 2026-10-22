# GPU5/H100 training source audit after a1eec62

## Result

The same-batch crosscheck places the behavioral discrepancy in the learned adapters, not a failure of H100 to serve the old adapter. GPU5 old minus H100 new is +22.20pp [17.45,27.71] on costly help. Both start adapters have the same byte-level SHA-256. This does not identify a hardware-only cause.

We recovered the historical trainer by applying the original 2026-10-05 TIS string replacements from the session record to GPU5's retained grpo.py.before_tis_20261005. The partner policy was recovered by reversing the recorded 2026-10-09 masked-partner addition. Both reconstructed files match the original training-contract SHA-256 exactly:

- train/grpo.py: 42d0ac44334c98327874a8a76971d3b2e21724b7827168599772e9b8572f9d95
- splitorder/scripted.py: e86afd05666fbcc4fd1a808ff5144a7b6f2ebc0f6d6f98755aebe33ddd0c8faf

The H100 trainer was reconstructed from 0be6654 plus the archived local_adaptations.patch; its SHA-256 is exactly 02caa3d919ef5269634c48dcc3a90ffb725c3f26f89c7466aff1b4bcf78d6846. Historical source copies are attached as .txt evidence, not applied to executable repository code. The attached diffs compare historical files to the H100 baseline before the already-reviewed runtime patch.

## CPU checks

- All 320 c0 training tasks for seed10 / 20 iterations / 16 groups agree exactly across versions.
- Replayed all 128 episodes in GPU5's actual first-iteration rollout through both versions, feeding the recorded focal and LLM-partner completions; every prompt, action and reward agrees with the original record. All six partner types are covered.
- Fixed-sigma team advantages agree exactly on those episodes.
- Trainer.encode, Trainer.step and Trainer.save have identical ASTs. Constructor differences add other-model support; the logprob difference adds optional Gemma logit soft-capping. Qwen uses EOS 151645, no softcap, device_map=null, fixed sigma, no masked partners, no prompt suffix, and want_tokens=true. New branches do not activate for this recorded configuration. The H100 local patch changes checkpoint cleanup and EOS selection; Qwen's selected EOS remains unchanged.
- The first sampled training batch already differs: old team mean 8.59375, new 9.109375, before the first optimizer update. Both start at KL=0. This is consistent with different sampled trajectories and does not prove their cause.

Limit: these are CPU replay and source checks, not numerical equality tests of GPU gradients. Live generation, GPU kernels, batching/scheduling, and full historical runtime dependencies remain possible sources. The current source audit found no active algorithm change explaining the Qwen team_c0 discrepancy; it does not prove complete equivalence of all runtime behavior.

## Proposed next bounded diagnostic (not launched)

Before any new training, fix a maximum of two additional H100 team_c0 seed10 runs, 20 iterations each, each fresh and preserving the exact existing contract. Independent fresh vLLM processes, unchanged server seed0 and request sampling behavior; no new request seed policy. Verify their it0 tensor files match the recorded initialization. Preserve all outputs in separate directories.

After both finish, evaluate one fixed batch containing Base, Base_b, original H100 it20, repeat1 it20, repeat2 it20, on the same native LHRSWDK development panel and unchanged decoding. Report all three H100 runs individually, plus differences to the same pooled Base and to the original H100 endpoint. Do not select the highest-effect run, extend budgets, or reinterpret task-seed bootstrap intervals as training-run uncertainty.

If repetitions vary widely, run-to-run variability becomes a stronger explanation. If both stay near the original H100 effect, investigate persistent training environment/numerical/sampling-path differences; this still does not prove a hardware cause. Two added runs only characterize a small bounded repeatability check, not a precise variance estimate or a new formal gate.

No automatic P1–P3 release follows either outcome. Original P0 failures remain. Mistral admission is a separate unresolved issue. No training, inference service, or new evaluation was launched during this audit.
