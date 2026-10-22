# Original GPU5 Team20 adapter transfer

Private release: https://github.com/abcabdl/multi-rl-coop/releases/tag/transfer-gpu5-team20-s10-20261022

Source: GPU5 `/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2/results/dose_run_20261005/team_c0_s10`.
The archive contains original it20 and it0 adapters/configs plus the original training contract, effective config and iteration log. The original run continued to iteration 40: its current config/log include that continuation; the transferred evaluation endpoint is explicitly the saved it0020 checkpoint. No optimizer states or base-model weights are included.

All seven files were verified on dev against SHA-256 calculated on GPU5. The it0 adapter hash is identical to the H100 P0 initialization: `532170e7d98ee5fd78b8e4f88b32fafba677d7248318548d06faa1d230a67a01`. The it20 adapter hash is `d535074a7ff09858a3863472414858537844ecb3511bcefe67d5ac7b0d395483`.

From the authenticated yixin repository checkout, run:

```bash
python3 reports/h100/receive_gpu5_team20.py
```

The script uses existing repository GitHub credentials, verifies both archive and extracted-file checksums, preserves all files, and starts no GPU job. It needs no extra Python packages. Default adapter location:

`/data/fd/zhangrunzhe/imported/gpu5_team20_s10/checkpoints/it0020`

The original adapter config retains its historical GPU5 base path. Do not rewrite it; explicitly select the matching local Qwen3-8B b968826 base at serving time.

P1–P3 remain paused. A successful download is not an evaluation result.
