# Agents in this repository

- CURRENT TASK (2026-10-22): `reports/H100_ANCHOR_DIAGNOSTIC_20261022.md` (bounded anchor diagnostic + second-family check). P1–P3 stay paused.

- Running experiments on the yixin H100 container: follow `RUNBOOK_H100.md` step by step; stop and report after P0.
- The experiment design is fixed in `reports/P7_H200_PLAN_20261020.md` (registered gates in `analysis/h200_gates.py`).
  Do not change training contracts, thresholds or seeds; report deviations instead.
- Never delete files (no rm / rmdir / git clean / find -delete); rename failed-job markers instead.
- Never open SSH connections, tunnels or listening ports other than vLLM on 127.0.0.1.
- Push only small summaries to the `h100-results` branch; never push rollouts, checkpoints, models or secrets.
