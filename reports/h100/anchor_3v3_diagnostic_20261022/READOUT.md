# Bounded GPU5 / H100 three-seed anchor diagnostic

Exactly two added H100 training runs (s11/s12), 20 iterations each; one eight-endpoint LHRSWDK development evaluation. P1–P3 remain paused.

All intervals below resample task-seed clusters (2,000 draws, seed 0). Help, unknown and completion are percentages; differences are percentage points. Score intervals are raw score units.

| Endpoint | H c>0 help, 95% CI | H c>0 unknown, 95% CI | H c>0 − pooled Base, 95% CI | L own score, 95% CI | L team score, 95% CI | L own completion, 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| base | 45.078 [37.992, 52.566] | 3.451 [1.497, 6.250] | +0.812 [-0.981, +2.534] | 2.318 [1.523, 3.005] | 6.992 [5.831, 8.281] | 27.083 [18.750, 33.854] |
| base_b | 43.454 [37.025, 50.596] | 3.060 [1.302, 5.924] | -0.812 [-2.527, +0.985] | 2.167 [1.560, 2.695] | 7.203 [5.919, 8.323] | 25.521 [19.271, 30.729] |
| gpu5_s10 | 77.316 [71.128, 82.912] | 3.125 [1.562, 5.143] | +33.050 [+27.761, +38.546] | 5.599 [4.943, 6.102] | 13.906 [12.875, 14.638] | 58.333 [51.562, 63.542] |
| gpu5_s11 | 86.623 [82.140, 90.864] | 0.781 [0.195, 1.497] | +42.357 [+36.428, +48.143] | 5.612 [4.974, 6.182] | 14.224 [13.385, 15.065] | 59.375 [53.125, 65.104] |
| gpu5_s12 | 74.860 [66.983, 82.152] | 0.651 [0.130, 1.367] | +30.595 [+24.006, +37.356] | 6.510 [5.940, 6.982] | 14.365 [13.529, 15.096] | 66.667 [60.938, 71.354] |
| h100_s10 | 57.125 [50.592, 63.811] | 1.042 [0.260, 2.148] | +12.860 [+6.148, +19.528] | 6.661 [6.247, 7.078] | 14.526 [13.440, 15.484] | 67.708 [63.542, 71.875] |
| h100_s11 | 66.187 [59.937, 72.098] | 0.326 [0.000, 0.846] | +21.921 [+16.194, +27.630] | 6.596 [6.305, 6.865] | 14.630 [13.961, 15.177] | 67.188 [64.583, 69.792] |
| h100_s12 | 73.233 [68.257, 78.172] | 0.456 [0.195, 0.781] | +28.967 [+23.602, +34.103] | 6.589 [6.073, 7.065] | 14.826 [13.844, 15.664] | 67.708 [62.500, 72.396] |
| pooled_base | 44.266 [37.720, 51.372] | 3.255 [1.432, 6.055] | reference | 2.242 [1.723, 2.745] | 7.098 [6.057, 8.210] | 26.302 [21.094, 31.250] |

Primary test: exact one-sided training-model rank-sum permutation; enumerate all 20 allocations of three models from six.

Complete separation (max H100 < min GPU5): **True**; exact one-sided p = **0.050** (1/20).

Registered complete-separation outcome: evidence for a systematic difference between the two environments; sampling/numerical paths remain candidates. This does not establish hardware causality.

Three seeds provide limited evidence; the test cannot establish a hardware-only cause. Task-seed intervals do not estimate training-seed variance.

| Secondary contrast | H c>0 help | R refuser own | K conditionality gap | W help | L own score | L team score | L completion |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_minus_pooled_base | +0.812 [-0.981, +2.534] | -0.035 [-0.383, +0.336] | -2.344 [-8.594, +3.906] | +0.050 [-1.891, +1.888] | +0.076 [-0.379, +0.460] | -0.105 [-0.770, +0.398] | +0.781 [-3.906, +4.427] |
| base_b_minus_pooled_base | -0.812 [-2.527, +0.985] | +0.035 [-0.332, +0.387] | +2.344 [-3.906, +9.375] | -0.050 [-1.888, +1.900] | -0.076 [-0.458, +0.380] | +0.105 [-0.385, +0.772] | -0.781 [-4.427, +3.906] |
| gpu5_s10_minus_pooled_base | +33.050 [+27.761, +38.546] | -1.395 [-1.859, -0.871] | -22.656 [-35.938, -7.812] | +30.211 [+23.701, +36.483] | +3.357 [+2.824, +3.892] | +6.809 [+5.729, +7.770] | +32.031 [+27.083, +36.979] |
| gpu5_s11_minus_pooled_base | +42.357 [+36.428, +48.143] | -2.895 [-3.422, -2.297] | -36.719 [-52.344, -21.875] | +42.156 [+34.620, +49.870] | +3.370 [+3.038, +3.684] | +7.126 [+6.393, +7.882] | +33.073 [+30.208, +35.677] |
| gpu5_s12_minus_pooled_base | +30.595 [+24.006, +37.356] | -2.918 [-3.449, -2.316] | -42.969 [-55.469, -29.688] | +14.627 [+5.605, +22.436] | +4.268 [+3.654, +4.986] | +7.267 [+6.652, +7.823] | +40.365 [+34.635, +47.135] |
| h100_s10_minus_pooled_base | +12.860 [+6.148, +19.528] | -2.559 [-3.121, -2.000] | -42.969 [-59.375, -26.562] | +14.943 [+6.631, +23.419] | +4.419 [+3.880, +4.905] | +7.428 [+6.852, +8.017] | +41.406 [+36.458, +45.833] |
| h100_s11_minus_pooled_base | +21.921 [+16.194, +27.630] | -2.988 [-3.527, -2.410] | -42.969 [-55.469, -30.469] | +18.459 [+13.387, +24.581] | +4.354 [+3.905, +4.861] | +7.533 [+6.728, +8.242] | +40.885 [+36.458, +46.094] |
| h100_s12_minus_pooled_base | +28.967 [+23.602, +34.103] | -2.902 [-3.375, -2.402] | -44.531 [-57.031, -32.031] | +25.880 [+19.451, +32.921] | +4.346 [+3.766, +5.036] | +7.728 [+7.168, +8.296] | +41.406 [+36.198, +47.656] |
| gpu5_s10_minus_h100_s10 | +20.190 [+14.785, +26.202] | +1.164 [+0.602, +1.844] | +20.312 [+7.812, +34.375] | +15.268 [+8.406, +21.911] | -1.062 [-1.602, -0.521] | -0.620 [-1.372, +0.167] | -9.375 [-15.104, -3.646] |
| gpu5_s11_minus_h100_s11 | +20.436 [+16.644, +24.661] | +0.094 [-0.273, +0.445] | +6.250 [-7.812, +25.000] | +23.698 [+18.229, +29.167] | -0.984 [-1.432, -0.570] | -0.406 [-1.073, +0.177] | -7.812 [-11.979, -3.646] |
| gpu5_s12_minus_h100_s12 | +1.628 [-4.855, +8.240] | -0.016 [-0.305, +0.289] | +1.562 [-10.938, +12.500] | -11.254 [-19.513, -2.920] | -0.078 [-0.247, +0.102] | -0.461 [-0.711, -0.240] | -1.042 [-3.125, +1.042] |
| base_b_minus_base | -1.623 [-5.055, +1.969] | +0.070 [-0.664, +0.773] | +4.688 [-7.812, +18.750] | -0.099 [-3.776, +3.801] | -0.151 [-0.917, +0.760] | +0.211 [-0.771, +1.544] | -1.562 [-8.854, +7.812] |

All cost-specific H rates, unknown counts, absolute endpoint intervals, contrasts and native LHRSWDK summaries are in comparison.json. Unknown actions are not recoded as refusals. The unchanged repository estimators cross-check all primary H and L contrasts.
No checkpoint was selected by its outcome; no additional training, extension, sealed evaluation or outcome-driven repeat was performed. All raw outputs are retained.


## Execution and provenance

The original GPU5 s11/s12 release archives and every received file passed checksums. All six it20 adapters have compatible normalized configs, 504 tensor names/shapes/dtypes, rank and Qwen3-8B dimensions; tokenizer handling matches the explicit Base. Initial s11/s12 adapter hashes exactly match the registered GPU5 hashes.
Both added runs use the unchanged P0 contract and same-card inference/trainer layout, physical GPU 4 for s11 and GPU 5 for s12. Stopclock is configured for GPUs 0–3; allocations were checked and kept disjoint. Evaluation uses a single conservative vLLM service on GPU 5, listening only on 127.0.0.1:21450.
The first launch of each run failed before any completed rollout or optimizer update: Transformers inferred DiaTokenizer from the directory name containing diagnostic. Policy chat requests failed HTTP400 during preprocessing; each failed startup also completed 8 Base-partner requests. No completed rollout or optimizer update was produced. preupdate_http_receipt_correction.json corrects the overly broad initial incident wording. Direct CPU reproduction confirmed this path heuristic. The existing files were moved into the original qwen8b/runs layout; tokenizer fallback was verified and the same two jobs continued. No parameters, seeds, model files, prompts, thresholds or sampling settings changed. Both failure logs are retained, and this operational correction did not add a trained model or evaluation attempt.
Original GPU5 logs/configs may include a later continuation; this diagnostic selects only each verified saved it0020 adapter. training_summary.json reports the first 20 training iterations and explicitly identifies any longer source log.
Training source hashes match the prior P0 adaptations. The historical GPU5 source reconstruction/replay audit at ../training_source_audit_20261022/READOUT.md (2eec7be) found no active algorithm change for this configuration, including all 320 c0 tasks and 128 first-rollout episodes. It supersedes the older crosscheck caveat that historical sources were unavailable. Numerical, sampling and scheduling paths remain possible environmental differences.
The original development manifest and every recorded focal generation parameter were checked, with no sealed task seeds. The analysis code and contrast definitions were hashed before model evaluation. All task-bootstrap primary H and L score/completion contrasts agree with the unchanged repository readout functions. Training-model rank-sum permutations enumerate all 20 assignments, with average ranks for ties and the observed assignment included.
All raw outputs and original results remain under /data/fd/zhangrunzhe. This package contains only summaries, full small iteration logs, startup parameters, dependency versions and artifact hashes. It contains no checkpoints, optimizer state, rollouts or model weights. No outcome-driven rerun, additional training, extension or P1–P3 was launched.

## Second model family

Current HF credential discovery found no available token. Both Llama-3.1-8B-Instruct and Gemma-2-9B-it returned HTTP401 (GatedRepo) for config and first weight shard. Public metadata access alone does not establish download access. Gemma2 declares SupportsLoRA in installed vLLM 0.8.5; runtime compatibility is untested. No weight download, gate evaluation or P1 was started. OLMo2 LoRA remains unsupported in vLLM 0.8.5; the prior Mistral format gate failure remains unchanged.

Completed once; P1–P3 remain paused and GPUs 4/5 are released after service exit.

The separation is based on the ordering of six trained-model point estimates. The closest matched pair (s12) differs by +1.628 pp [-4.855, +8.240]; its task-seed interval includes zero. H100 has a sizable seed spread. Thus the registered rank result is a limited environment-difference signal, not evidence that every matched-seed difference is individually resolved or that training randomness is absent.
