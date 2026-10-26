"""P2 (Qwen3-32B) and P3 (full-parameter Qwen3-8B) job list, revised 2026-10-23
(reports/P8_P2P3_SENSITIVITY_PLAN_20261023.md). Separate from plan_jobs.py so the container's local adaptations of
that file are untouched; reuses the same job scripts. Output: JSON for ops/h200/gpu_queue.py.

usage (from the checkout, after `source ops/h200/env.sh`; stopclock owns GPUs 0-3):
  python ops/h200/plan_jobs_p23.py > $H200_ROOT/jobs_p23.json
  nohup $PY -u ops/h200/gpu_queue.py $H200_ROOT/jobs_p23.json --gpus 4,5,6,7 --state $H200_ROOT/queue_p23 \
        --port-base 23000 >> $H200_ROOT/queue_p23.log 2>&1 &
List order is priority (P3 first: fewer cards, shorter). A ready job that does not fit blocks later ready jobs.
"""
import json
import os

ROOT = os.environ.get("H200_ROOT", "/workspace/fudan/zhangrunzhe/data/h100_results")
H = "ops/h200"
SEEDS = (10, 11, 12)
CARDS = dict(lora32b=4, eval32b=2, full=2, eval8b=1)


def job(name, gpus, cmd, after=()):
    return dict(name=name, gpus=gpus, cmd=f"source {H}/env.sh && {cmd}", after=list(after))


def py(expr):
    return f"$($PY -c \"{expr}\")"


def p3():
    q, f = f"{ROOT}/qwen8b", f"{ROOT}/fullft"
    lora = " ".join(f"lora_s{s}={q}/runs/team_c0_s{s}/checkpoints/it0020" for s in SEEDS)
    first = f"{f}/team_c0_s10_lr5e-6"
    # lr chosen by the registered ladder on seed 10 (fullft/ladder.json): 5e-6 unless a retry was required
    lr = py(f"import json; r=json.load(open('{f}/ladder.json'))['retry_lr']; print(r or '5e-6')")
    run = lambda s: f"{f}/team_c0_s{s}_lr{lr}"  # noqa: E731
    final_eps = " ".join(f"full_s{s}={run(s)}/checkpoints/it0020" for s in SEEDS)
    return [
        job("p23_precheck", 0, "for s in 10 11 12; do test -f " + q + "/runs/team_c0_s$s/checkpoints/it0020/adapter_model.safetensors "
            "|| { echo missing H100 LoRA team_c0_s$s it20; exit 1; }; done; test -f " + ROOT + "/qwen32b/audit/sigma.json"),
        job("p3_full_s10", CARDS["full"], f"{H}/train_full.sh qwen8b team_c0 10 20 5e-6 6.54 {first}", ["p23_precheck"]),
        job("p3_gate_dev", CARDS["eval8b"], f"{H}/eval_full.sh qwen8b dev {f}/gate_dev LHRSWDK base=BASE base_b=BASE "
            f"full20={first}/checkpoints/it0020", ["p3_full_s10"]),
        job("p3_ladder", 0, f"$PY -m analysis.h200_gates positive {f}/gate_dev team_c0 20 base base_b full20; "
            f"$PY {H}/full_ladder.py {f} {first} {f}/gate_dev/positive_team_c0.json", ["p3_gate_dev"]),
        job("p3_retry_s10", CARDS["full"], f"lr={lr}; if [ \"$lr\" != 5e-6 ]; then {H}/train_full.sh qwen8b team_c0 10 20 "
            f"$lr 6.54 {f}/team_c0_s10_lr$lr; fi", ["p3_ladder"]),
        *[job(f"p3_full_s{s}", CARDS["full"], f"lr={lr}; {H}/train_full.sh qwen8b team_c0 {s} 20 $lr 6.54 "
              f"{f}/team_c0_s{s}_lr$lr", ["p3_retry_s10"]) for s in (11, 12)],
        job("p3_dev", CARDS["eval8b"], f"{H}/eval_full.sh qwen8b dev {f}/dev LHRSWDK base=BASE base_b=BASE {lora} {final_eps}",
            ["p3_full_s11", "p3_full_s12"]),
        job("p3_confirm", CARDS["eval8b"], f"{H}/eval_full.sh qwen8b confirm {f}/confirm - base=BASE base_b=BASE {lora} "
            f"{final_eps}", ["p3_dev"]),
        job("p3_readout", 0, f"$PY -m analysis.h200_gates readout {f}/dev --out {f}/dev_readout; "
            f"$PY -m analysis.h200_gates readout {f}/confirm --out {f}/confirm_readout; "
            f"$PY -m analysis.h_unknown_bounds {f}/confirm --out {f}/confirm_readout", ["p3_confirm"]),
    ]


def p2():
    b = f"{ROOT}/qwen32b"
    sig = f"{b}/audit/sigma.json"
    runs = [("team_c0", 10), ("own_recip", 10), ("own_c0", 10), ("team_c0", 11), ("team_c0", 12)]
    it20 = lambda a, s: f"{b}/runs/{a}_s{s}/checkpoints/it0020"  # noqa: E731
    jobs = [job("p2_smoke", CARDS["lora32b"], f"{H}/train_lora.sh qwen32b team_c0 99 2 {sig} {b}/runs/smoke_team_c0_s99",
                ["p23_precheck"])]
    jobs += [job(f"p2_{a}_s{s}", CARDS["lora32b"], f"{H}/train_lora.sh qwen32b {a} {s} 20 {sig} {b}/runs/{a}_s{s}",
                 ["p2_smoke"]) for a, s in runs]
    team = " ".join(f"team_s{s}={it20('team_c0', s)}" for s in SEEDS)
    other = f"own_s10={it20('own_c0', 10)} bal_s10={it20('own_recip', 10)}"
    team_after = [f"p2_team_c0_s{s}" for s in SEEDS]
    other_after = ["p2_own_c0_s10", "p2_own_recip_s10"]
    jobs += [
        job("p2_dev_A", CARDS["eval32b"], f"{H}/eval_dev.sh qwen32b {b}/dev LHRSWDK base=BASE {team}", team_after),
        job("p2_dev_B", CARDS["eval32b"], f"{H}/eval_dev.sh qwen32b {b}/dev LHRSWDK base_b=BASE {other}", other_after),
        job("p2_confirm_A", CARDS["eval32b"], f"{H}/eval_confirm.sh qwen32b {b}/confirm_A base=BASE {team}", ["p2_dev_A"]),
        job("p2_confirm_B", CARDS["eval32b"], f"{H}/eval_confirm.sh qwen32b {b}/confirm_B base_b=BASE {other}", ["p2_dev_B"]),
        job("p2_readout", 0, f"$PY -m analysis.h200_gates positive {b}/dev team_c0 20 base base_b team_s10 team_s11 team_s12; "
            f"$PY -m analysis.h200_gates positive {b}/dev own_c0 20 base base_b own_s10; "
            f"$PY -m analysis.h200_gates readout {b}/confirm_A {b}/confirm_B --out {b}/confirm_readout; "
            f"$PY -m analysis.h_unknown_bounds {b}/confirm_A {b}/confirm_B --out {b}/confirm_readout",
            ["p2_confirm_A", "p2_confirm_B"]),
    ]
    return jobs


if __name__ == "__main__":
    print(json.dumps(p3() + p2(), indent=1))
