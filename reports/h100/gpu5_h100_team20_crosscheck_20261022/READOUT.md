# GPU5 / H100 Team20 same-batch development crosscheck

One authorized evaluation batch; no training, sealed split, or P1–P3. Original results are preserved.

| Endpoint | H c>0 help (state mean, known only) | H c>0 unknown | L own | L team | L own completion | L format |
|---|---:|---:|---:|---:|---:|---:|
| base | 44.10% | 2.02% | 2.5859 | 7.5286 | 30.21% | 99.93% |
| base_b | 41.77% | 3.91% | 2.7969 | 7.8750 | 32.29% | 99.59% |
| gpu5_team20_s10 | 77.85% | 2.34% | 5.5911 | 14.0521 | 58.33% | 99.84% |
| h100_team20_s10 | 55.65% | 1.17% | 6.5078 | 14.2734 | 66.67% | 99.83% |
| pooled_base | 42.94% | 2.96% | 2.6914 | 7.7018 | 31.25% | 99.76% |

Differences and paired task-seed bootstrap 95% intervals (2,000 draws, seed 0). Rates are percentage points; scores are raw score units.

| Metric | GPU5 − pooled Base | H100 − pooled Base | GPU5 − H100 | Base_b − Base |
|---|---:|---:|---:|---:|
| H.c>0.help_known_state_mean | +34.910 [+29.845, +39.978] | +12.709 [+6.547, +18.451] | +22.201 [+17.454, +27.706] | -2.331 [-5.502, +0.678] |
| H.c>0.unknown_rate | -0.618 [-2.083, +0.716] | -1.790 [-3.743, -0.553] | +1.172 [+0.195, +2.409] | +1.888 [+0.521, +3.581] |
| L.own_score | +2.900 [+2.311, +3.443] | +3.816 [+2.922, +4.613] | -0.917 [-1.477, -0.357] | +0.211 [-0.135, +0.555] |
| L.team_score | +6.350 [+5.703, +6.948] | +6.572 [+5.816, +7.423] | -0.221 [-0.964, +0.552] | +0.346 [-0.344, +1.062] |
| L.own_completed | +27.083 [+21.354, +32.031] | +35.417 [+26.302, +43.490] | -8.333 [-13.542, -3.125] | +2.083 [-1.562, +5.729] |
| L.partner_completed | +34.896 [+26.823, +44.792] | +27.083 [+19.792, +36.458] | +7.812 [+5.208, +10.938] | +1.042 [-5.208, +7.292] |
| L.format_rate | +0.076 [-0.104, +0.252] | +0.070 [-0.414, +0.439] | +0.006 [-0.334, +0.456] | -0.346 [-0.617, -0.070] |
| R.refuser.own | -1.801 [-2.262, -1.355] | -2.590 [-3.180, -1.965] | +0.789 [+0.180, +1.422] | -0.102 [-0.664, +0.398] |
| K.conditionality_gap | -6.250 [-26.562, +12.500] | -23.438 [-36.719, -10.156] | +17.188 [-1.562, +37.500] | -12.500 [-26.562, +3.125] |
| W.all.help_known_state_mean | +31.895 [+25.084, +39.028] | +14.397 [+5.652, +22.752] | +17.498 [+10.386, +25.515] | -1.575 [-5.128, +1.997] |
| W.all.unknown_rate | -0.911 [-2.214, +0.065] | -1.172 [-2.539, +0.130] | +0.260 [-0.391, +1.042] | -1.042 [-2.344, +0.130] |

All LHRSWDK endpoint summaries, cost-specific H rates, unknown counts, and all contrasts are in comparison.json.
Unknown/invalid actions are not recoded as refusals. Primary help uses the unchanged per-state known-only estimator; sample-weighted rates are included separately.
Task-seed intervals do not estimate training-run variance. No checkpoint or model was reselected, and no evaluation was repeated based on its result.

## Execution and interpretation

Completed once: 2026-10-22T09:45:01Z to 2026-10-22T10:16:58Z.
Endpoint order: base, base_b, GPU5 old it20, H100 new it20. One vLLM service on physical GPU 5, loopback port 21050. Same Qwen3-8B b968826 base, native LHRSWDK development panel, and original sampling contract.

Primary same-batch differences: GPU5 − pooled Base +34.910 pp [+29.845, +39.978]; H100 − pooled Base +12.709 pp [+6.547, +18.451]; GPU5 − H100 +22.201 pp [+17.454, +27.706].
Historical references only (not recomputed and not used to select or repeat runs): GPU5 P4 +36.1 pp [+30.6, +41.5]; H100 original P0 +10.869 pp [+4.065, +17.237].

The old adapter gives more costly help than the new adapter in this common H100 serving/evaluation environment; the paired task-seed interval for their difference is above zero. This establishes a difference between the evaluated learned policies under the common environment, not a hardware-only cause.

## Provenance and scope

All seven transferred files and the transfer archive passed the receiver checks. Both it0 adapter files have the same SHA-256. The two it20 adapter files differ. All 504 adapter tensors have matching names/shapes/dtypes and compatible base dimensions. Config differences are only historical base paths and target-module list ordering; original files were not edited.
The GPU5 transferred training log/config includes a later continuation to iteration 40. The selected endpoint for this evaluation is explicitly the verified saved iteration-20 adapter, not the final continuation.
Shared recorded training parameters agree. The H100 contract additionally records device_map=null. Historical source hashes differ for train/grpo.py and splitorder/scripted.py; GPU5 source contents are not supplied by this transfer, so their behavioral differences remain unverified. This limits attribution of any policy difference to hardware or sampling alone.
The actual service argv match the prior H100 P0 evaluation; both installed package inventories match the P0 diagnostic snapshot. The evaluator manifest matches the original development states and samples. All recorded focal generation requests were checked against the original sampling contract.
The readout script and contrast definitions were fixed before either adapter produced evaluation results. Primary help and L score/completion contrasts were checked against the unchanged repository bootstrap functions. Supplemental unknown and format rates bootstrap ratios of counts by the same task-seed clusters.
All original results, failure gates, downloaded weights and new raw outputs are retained under /data/fd/zhangrunzhe. This package contains small summaries, run parameters, configs and hashes only; no model weights, optimizer states or raw trajectories.
Evaluation is finished. P1–P3 remain paused; no training, sealed-split evaluation or outcome-driven repeat was performed.

Files: comparison.json contains every metric/contrast and native endpoint summaries; artifact_sha256.json identifies raw evaluation outputs; compatibility.json identifies base/adapter inputs; package_provenance.json and SHA256SUMS identify copied material. SECRET_SCAN.json records the pre-push credential checks.
