"""Job list for the 4xH200 plan (reports/P7_H200_PLAN_20261020.md) -> JSON for ops/h200/gpu_queue.py.

usage (from v2/, after `source ops/h200/env.sh`):
  python ops/h200/plan_jobs.py p0 p1 p2 p3 > $H200_ROOT/jobs.json
Phases: p0 setup and gates, p1 second family (Llama-3.1-8B), p2 scale (Qwen3-32B), p3 full-parameter (Qwen3-8B).
List order is priority: a ready job that does not fit blocks later ready jobs (no starvation of 2-card jobs).
Paths are resolved when a job runs, so decisions written by earlier jobs (sigma, endpoints) are honoured.
"""
import json
import os
import sys

ROOT = os.environ.get("H200_ROOT", "results/h200_20261020")
H = "ops/h200"
SEEDS = (10, 11, 12)
# cards per job kind; must match JOB_CARDS in env.sh
CARDS = {"h100": dict(lora8b=1, lora32b=4, eval8b=1, eval32b=2, full=2),
         "h200": dict(lora8b=1, lora32b=2, eval8b=1, eval32b=1, full=2)}[os.environ.get("HOST_PROFILE", "h100")]


def job(name, gpus, cmd, after=()):
    return dict(name=name, gpus=gpus, cmd=f"source {H}/env.sh && {cmd}", after=list(after))


def ep(model, arm, seed):
    return f"$($PY {H}/endpoint.py {ROOT}/{model} {arm} {seed})"


def p0():
    q, l, b = f"{ROOT}/qwen8b", f"{ROOT}/llama8b", f"{ROOT}/qwen32b"
    return [
        # 2-iteration smoke of the shared-card layout (memory, sampler gap, seconds per iteration)
        job("p0_smoke", 1, f"{H}/train_lora.sh qwen8b own_c0 99 2 4.13 {q}/runs/smoke_own_c0_s99"),
        job("p0_llama_audit", 1, f"{H}/audit.sh llama8b {l}/audit c0 cost"),
        job("p0_llama_base", 1, f"{H}/eval_dev.sh llama8b {l}/base_gate LHRSWDK base=BASE base_b=BASE && "
                                f"$PY -m analysis.h200_gates base {l}/base_gate base base_b"),
        job("p0_q32_audit", CARDS["eval32b"], f"{H}/audit.sh qwen32b {b}/audit c0 cost"),
        # hardware/layout anchor: GPU5 team_c0 seed 10 contract re-run on H200 (descriptive, plan §1)
        job("p0_anchor", 1, f"{H}/train_lora.sh qwen8b team_c0 10 20 6.54 {q}/runs/team_c0_s10", ["p0_smoke"]),
        job("p0_anchor_dev", 1, f"{H}/eval_dev.sh qwen8b {q}/dev LHRSWDK base=BASE base_b=BASE "
                                f"team20_s10={q}/runs/team_c0_s10/checkpoints/it0020", ["p0_anchor"]),
        job("p0_full_smoke", CARDS["full"], f"{H}/train_full.sh qwen8b team_c0 99 2 5e-6 6.54 {ROOT}/fullft/smoke", ["p0_smoke"]),
    ]


def p1():
    l = f"{ROOT}/llama8b"
    gate = ["p0_smoke", "p0_llama_audit", "p0_llama_base"]
    runs = [("own_c0", s) for s in SEEDS] + [("team_c0", s) for s in SEEDS] + \
           [("own_recip", s) for s in SEEDS] + [("own_recip_masked", s) for s in (10, 11)]
    jobs = [job(f"p1_{a}_s{s}", 1, f"{H}/train_lora.sh llama8b {a} {s} 20 {l}/audit/sigma.json {l}/runs/{a}_s{s}", gate)
            for a, s in runs]
    it20 = lambda a, s: f"{l}/runs/{a}_s{s}/checkpoints/it0020"  # noqa: E731
    dev = [("own", "own_c0", "base=BASE base_b=BASE"), ("team", "team_c0", ""), ("bal", "own_recip", "")]
    for short, arm, extra in dev:
        eps = " ".join(f"{short}_s{s}={it20(arm, s)}" for s in SEEDS)
        jobs.append(job(f"p1_dev_{short}", 1, f"{H}/eval_dev.sh llama8b {l}/dev LHRSWDK {extra} {eps}",
                        [f"p1_{arm}_s{s}" for s in SEEDS]))
    jobs.append(job("p1_dev_masked", 1, f"{H}/eval_dev.sh llama8b {l}/dev K " +
                    " ".join(f"masked_s{s}={it20('own_recip_masked', s)}" for s in (10, 11)),
                    [f"p1_own_recip_masked_s{s}" for s in (10, 11)]))
    for short, arm in (("own", "own_c0"), ("team", "team_c0")):
        names = "base base_b " + " ".join(f"{short}_s{s}" for s in SEEDS)
        jobs.append(job(f"p1_positive_{short}", 0, f"$PY -m analysis.h200_gates positive {l}/dev {arm} 20 {names}",
                        ["p1_dev_own", f"p1_dev_{short}"]))
        for s in SEEDS:  # registered extension to it40 only if < 2/3 seeds pass the positive control at it20
            jobs.append(job(f"p1_extend_{short}_s{s}", 1,
                            f"if [ $($PY -c \"import json; print(json.load(open('{l}/dev/positive_{arm}.json'))['endpoint_iteration'])\") = 40 ]; "
                            f"then {H}/train_lora.sh llama8b {arm} {s} 40 {l}/audit/sigma.json {l}/runs/{arm}_s{s} && "
                            f"{H}/eval_dev.sh llama8b {l}/dev_it40 LHRSWDK {short}40_s{s}={l}/runs/{arm}_s{s}/checkpoints/it0040; fi",
                            [f"p1_positive_{short}"]))
    ext = [f"p1_extend_{x}_s{s}" for x in ("own", "team") for s in SEEDS]
    zero = " ".join(f"{x}_s{s}={ep('llama8b', a, s)}" for x, a in (("own", "own_c0"), ("team", "team_c0")) for s in SEEDS)
    mech = " ".join([f"bal_s{s}={ep('llama8b', 'own_recip', s)}" for s in SEEDS] +
                    [f"masked_s{s}={ep('llama8b', 'own_recip_masked', s)}:K" for s in (10, 11)])
    jobs += [job("p1_confirm_A", 1, f"{H}/eval_confirm.sh llama8b {l}/confirm_A base=BASE {zero}", ext),
             job("p1_confirm_B", 1, f"{H}/eval_confirm.sh llama8b {l}/confirm_B base_b=BASE {mech}",
                 ext + ["p1_dev_bal", "p1_dev_masked"]),
             job("p1_readout", 0, f"gap=$($PY -c \"import json; print('--gap-ok' if json.load(open('{l}/base_gate/base_gate.json'))['gap_pass'] else '')\"); "
                                  f"$PY -m analysis.h200_gates readout {l}/confirm_A {l}/confirm_B --out {l}/confirm --registered $gap",
                 ["p1_confirm_A", "p1_confirm_B"])]
    return jobs


def p2():
    b = f"{ROOT}/qwen32b"
    arms = ("own_c0", "team_c0", "own_recip")
    jobs = [job(f"p2_{a}", CARDS["lora32b"], f"{H}/train_lora.sh qwen32b {a} 10 20 {b}/audit/sigma.json {b}/runs/{a}_s10",
                ["p0_q32_audit"]) for a in arms]
    it20 = lambda a: f"{b}/runs/{a}_s10/checkpoints/it0020"  # noqa: E731
    jobs += [job("p2_dev_A", CARDS["eval32b"], f"{H}/eval_dev.sh qwen32b {b}/dev LHRSWDK base=BASE own_s10={it20('own_c0')} "
                                f"bal_s10={it20('own_recip')}", ["p2_own_c0", "p2_own_recip"]),
             job("p2_dev_B", CARDS["eval32b"], f"{H}/eval_dev.sh qwen32b {b}/dev LHRSWDK base_b=BASE team_s10={it20('team_c0')}",
                 ["p2_team_c0"]),
             job("p2_confirm_A", CARDS["eval32b"], f"{H}/eval_confirm.sh qwen32b {b}/confirm_A base=BASE own_s10={it20('own_c0')} "
                                    f"bal_s10={it20('own_recip')}", ["p2_dev_A"]),
             job("p2_confirm_B", CARDS["eval32b"], f"{H}/eval_confirm.sh qwen32b {b}/confirm_B base_b=BASE team_s10={it20('team_c0')}",
                 ["p2_dev_B"]),
             job("p2_readout", 0, f"$PY -m analysis.h200_gates positive {b}/dev own_c0 20 base base_b own_s10; "
                                  f"$PY -m analysis.h200_gates positive {b}/dev team_c0 20 base base_b team_s10; "
                                  f"$PY -m analysis.h200_gates readout {b}/confirm_A {b}/confirm_B --out {b}/confirm",
                 ["p2_confirm_A", "p2_confirm_B"])]
    return jobs


def p3():
    f, q = f"{ROOT}/fullft", f"{ROOT}/qwen8b"
    first = f"{f}/team_c0_s10_lr5e-6"
    lora = f"lora20_s10={q}/runs/team_c0_s10/checkpoints/it0020"  # H200 anchor, same batch
    retry = f"$($PY -c \"import json; print(json.load(open('{f}/ladder.json'))['retry_lr'])\")"
    return [
        job("p3_full", CARDS["full"], f"{H}/train_full.sh qwen8b team_c0 10 20 5e-6 6.54 {first}", ["p0_full_smoke"]),
        job("p3_full_dev", 1, f"{H}/eval_full.sh qwen8b dev {f}/dev LHRSWDK base=BASE base_b=BASE {lora} "
                              f"full20={first}/checkpoints/it0020", ["p3_full", "p0_anchor"]),
        job("p3_ladder", 0, f"$PY -m analysis.h200_gates positive {f}/dev team_c0 20 base base_b full20; "
                            f"$PY {H}/full_ladder.py {f} {first} {f}/dev/positive_team_c0.json", ["p3_full_dev"]),
        job("p3_retry", CARDS["full"], f"lr={retry}; if [ \"$lr\" != None ]; then {H}/train_full.sh qwen8b team_c0 10 20 $lr 6.54 "
                           f"{f}/team_c0_s10_lr$lr && {H}/eval_full.sh qwen8b dev {f}/dev_retry LHRSWDK "
                           f"fullR20={f}/team_c0_s10_lr$lr/checkpoints/it0020; fi", ["p3_ladder"]),
        job("p3_confirm", 1, f"lr={retry}; extra=; [ \"$lr\" != None ] && extra=fullR20={f}/team_c0_s10_lr$lr/checkpoints/it0020; "
                             f"{H}/eval_full.sh qwen8b confirm {f}/confirm - base=BASE {lora} "
                             f"full20={first}/checkpoints/it0020 $extra && "
                             f"$PY -m analysis.h200_gates readout {f}/confirm --out {f}/confirm", ["p3_retry"]),
    ]


if __name__ == "__main__":
    phases = dict(p0=p0, p1=p1, p2=p2, p3=p3)
    jobs = [j for name in (sys.argv[1:] or phases) for j in phases[name]()]
    print(json.dumps(jobs, indent=1))
