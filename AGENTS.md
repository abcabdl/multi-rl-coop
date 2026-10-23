# Agents in this repository

- CURRENT TASK (2026-10-23): `reports/P8_P2P3_SENSITIVITY_PLAN_20261023.md` — unknown-rate bounds (CPU) first, then P3 (3-seed full FT) and P2 (32B, smoke-gated) via `ops/h200/plan_jobs_p23.py` on GPUs 4-7 only.

- Running experiments on the yixin H100 container: follow `RUNBOOK_H100.md` step by step; stop and report after P0.
- The experiment design is fixed in `reports/P7_H200_PLAN_20261020.md` (registered gates in `analysis/h200_gates.py`).
  Do not change training contracts, thresholds or seeds; report deviations instead.
- Never delete files (no rm / rmdir / git clean / find -delete); rename failed-job markers instead.
- Never open SSH connections, tunnels or listening ports other than vLLM on 127.0.0.1.
- Push only small summaries to the `h100-results` branch; never push rollouts, checkpoints, models or secrets.
