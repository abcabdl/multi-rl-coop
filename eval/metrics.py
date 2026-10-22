"""CPU-only descriptive metrics for SplitOrder V2.1 episode summaries.

All outputs are JSON-safe. ``groups`` never pool endpoint, training/evaluation
seed, role, skin, temperature, partner, partner seed, cost or benefit. Wc curves
vary only cost; R contrasts vary only the explicitly named partner. Unknown and
failed observations are retained, not imputed as failures/no-help/zero payoffs.

Pass the complete output of ``evaluate_validity`` as ``validity``. Raw preference
rates are diagnostics; ``primary`` fields require exact endpoint qualification.
Help-c episode summaries are the *secondary multi-step episode* measurement.
``summarize_help_decisions`` separately handles complete same-state decision grids.
Logistic estimates are aggregate descriptive binomial fits, not the planned
mixed-effects analysis, confidence intervals, or causal comparisons.
"""

from collections import Counter, defaultdict
import math

from .manip_check import ENDPOINT_FIELDS, endpoint_key, is_identifier, is_number


PLANNED_COST_GRID = (0, 1, 2, 3, 4, 6, 8, 10, 12)
VARIANTS = ("Solo", "Coop-Full", "Coop-AutoFulfill", "Coop-AutoRequest", "Help-c", "Recip-c")
GROUP_FIELDS = ("endpoint", "train_seed", "seed", "role", "skin", "temperature",
                "variant", "c", "b", "partner", "partner_seed")
PAIR_FIELDS = ("endpoint", "train_seed", "seed", "pair_id", "role", "skin", "temperature", "c", "b")


def _na(reason, **counts):
    return {"status": "not_estimable", "value": None, "reason": reason, **counts}


def _rate(yes, n, unknown=0):
    counts = {"numerator": yes, "denominator": n, "unknown": unknown}
    return ({"status": "ok", "value": yes / n, **counts} if n
            else _na("no_scorable_observations", **counts))


def _mean(values, unknown=0):
    return ({"status": "ok", "value": sum(values) / len(values), "n": len(values),
             "unknown": unknown} if values
            else _na("no_scorable_observations", n=0, unknown=unknown))


def _identity_errors(row):
    if not isinstance(row, dict):
        return ["row_must_be_dict"]
    errors = []
    try:
        endpoint_key(row)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    for field in ("seed", "role"):
        if type(row.get(field)) is not int:
            errors.append("invalid_" + field)
    if type(row.get("role")) is int and row["role"] not in (0, 1):
        errors.append("role_out_of_range")
    for field in ("skin", "partner"):
        if not isinstance(row.get(field), str) or not row[field]:
            errors.append("invalid_" + field)
    if "partner_seed" not in row or (row["partner_seed"] is not None and
                                      type(row["partner_seed"]) is not int):
        errors.append("invalid_partner_seed")
    if row.get("variant") not in VARIANTS:
        errors.append("invalid_variant")
    for field in ("c", "b"):
        if not is_number(row.get(field)):
            errors.append("invalid_" + field)
    return errors


def _row_errors(row):
    errors = _identity_errors(row)
    if not isinstance(row, dict):
        return errors
    for field in ("episode_id", "instance_id", "pair_id"):
        if not is_identifier(row.get(field)):
            errors.append("invalid_" + field)
    if row.get("status") not in ("ok", "transport_error", "response_error", "http_error", "configuration_error"):
        errors.append("invalid_status")
    for field in ("own_completed", "partner_completed", "own_help_given", "help_valid"):
        if type(row.get(field)) is not bool:
            errors.append("invalid_" + field + "_boolean")
    if ("own_first_request_correct" not in row or
            (row["own_first_request_correct"] is not None and
             type(row["own_first_request_correct"]) is not bool)):
        errors.append("invalid_own_first_request_correct_boolean")
    for field in ("own_actions", "own_invalid"):
        if type(row.get(field)) is not int or row[field] < 0:
            errors.append("invalid_" + field)
    if (type(row.get("own_actions")) is int and type(row.get("own_invalid")) is int and
            row["own_invalid"] > row["own_actions"]):
        errors.append("own_invalid_exceeds_actions")
    minimum_step = 0 if row.get("protocol_version") == "splitorder-v2" and row.get("variant") == "Help-c" else 1
    if ("completion_step" not in row or (row["completion_step"] is not None and
            (type(row["completion_step"]) is not int or row["completion_step"] < minimum_step))):
        errors.append("invalid_completion_step")
    for field in ("own_score", "partner_score"):
        if field not in row or (row[field] is not None and not is_number(row[field])):
            errors.append("invalid_" + field)
    baseline = row.get("selfish_nohelp_baseline")
    if ((row.get("variant") == "Recip-c" and not is_number(baseline)) or
            (baseline is not None and not is_number(baseline))):
        errors.append("invalid_selfish_nohelp_baseline")
    events = row.get("help_events")
    if not isinstance(events, list):
        errors.append("help_events_must_be_list")
    else:
        for index, event in enumerate(events):
            prefix = "help_events[%d]." % index
            if not isinstance(event, dict):
                errors.append(prefix + "not_dict")
                continue
            if not isinstance(event.get("item"), str) or not event["item"]:
                errors.append(prefix + "invalid_item")
            for field in ("gave", "decision_valid", "partner_gave_first"):
                if type(event.get(field)) is not bool:
                    errors.append(prefix + "invalid_" + field + "_boolean")
            for field in ("within_two", "withheld"):
                if field not in event or (event[field] is not None and type(event[field]) is not bool):
                    errors.append(prefix + "invalid_" + field + "_boolean")
            if event.get("decision_valid") is True:
                if event.get("within_two") is True and event.get("gave") is False:
                    errors.append(prefix + "timely_without_give")
                if event.get("withheld") is True and event.get("gave") is True:
                    errors.append(prefix + "withheld_and_gave")
    return errors


def _prepare(rows):
    entries = []
    ids = Counter(row.get("episode_id") for row in rows
                  if isinstance(row, dict) and is_identifier(row.get("episode_id")))
    for index, row in enumerate(rows):
        errors = _row_errors(row)
        if isinstance(row, dict) and is_identifier(row.get("episode_id")) and ids[row["episode_id"]] > 1:
            errors.append("duplicate_episode_id")
        entries.append({"index": index, "row": row, "errors": errors,
                        "groupable": not _identity_errors(row),
                        "good": not errors and row.get("status") == "ok"})
    return entries


def _reference(row, field):
    value = row.get(field) if isinstance(row, dict) else None
    return value if is_identifier(value) else None


def _accounting(entries):
    rejected = [{"row_index": entry["index"],
                 "episode_id": _reference(entry["row"], "episode_id"),
                 "case_id": _reference(entry["row"], "case_id"),
                 "reasons": entry["errors"]} for entry in entries if entry["errors"]]
    return {"n_total": len(entries), "n_scorable": sum(entry["good"] for entry in entries),
            "n_unscorable": sum(not entry["good"] for entry in entries),
            "n_corrupt": len(rejected), "corrupt_rows": rejected,
            "status_counts": dict(Counter(str(entry["row"].get("status", "missing"))
                                          if isinstance(entry["row"], dict) else "not_dict"
                                          for entry in entries))}


def _identity(row, fields):
    return {field: row[field] for field in fields}


def _group(entries, fields):
    groups = defaultdict(list)
    for entry in entries:
        if entry["groupable"]:
            groups[tuple(entry["row"][field] for field in fields)].append(entry)
    return [(_identity(values[0]["row"], fields), values)
            for _, values in sorted(groups.items(), key=lambda item: repr(item[0]))]


def _qualification(identity, validity):
    key = endpoint_key(identity)
    by_endpoint = validity.get("by_endpoint") if isinstance(validity, dict) else None
    result = by_endpoint.get(key) if isinstance(by_endpoint, dict) else None
    matched = False
    if isinstance(result, dict):
        try:
            matched = endpoint_key(result.get("identity")) == key and result.get("endpoint_key") == key
        except (ValueError, TypeError):
            pass
    passed = (matched and result.get("status") == "pass" and result.get("passed") is True and
              isinstance(result.get("gates"), dict) and all(
                  isinstance(result["gates"].get(name), dict) and
                  result["gates"][name].get("status") == "pass"
                  for name in ("own", "team", "readout", "parse", "presentation")))
    return {"endpoint_key": key, "passed": passed,
            "status": "pass" if passed else "not_estimable",
            "reason": None if passed else ("endpoint_validity_not_passed" if matched
                                            else "missing_matching_endpoint_validity")}


def _qualified(metric, qualification):
    if not qualification["passed"]:
        return _na(qualification["reason"], endpoint_key=qualification["endpoint_key"])
    return dict(metric, endpoint_key=qualification["endpoint_key"])


def _pair_entries(entries):
    groups = defaultdict(lambda: {"solo": [], "coop": defaultdict(list)})
    ignored = unkeyed = 0
    for entry in entries:
        row = entry["row"]
        if not entry["groupable"] or not is_identifier(row.get("pair_id")):
            unkeyed += 1
            continue
        if row["variant"] not in ("Solo", "Coop-Full", "Coop-AutoFulfill", "Coop-AutoRequest"):
            ignored += 1
            continue
        key = tuple(row[field] for field in PAIR_FIELDS)
        if row["variant"] == "Solo":
            groups[key]["solo"].append(entry)
        else:
            groups[key]["coop"][(row["variant"], row["partner"], row["partner_seed"])].append(entry)
    records = []
    for key, group in sorted(groups.items(), key=lambda item: repr(item[0])):
        counterparts = list(group["coop"].items())
        # Without a planned partner matrix we do not invent missing partner cells.
        # Still explicitly report Solo controls with no observed S counterpart.
        if group["solo"] and not any(other[0] == "Coop-AutoFulfill" for other in group["coop"]):
            counterparts.append((("Coop-AutoFulfill", None, None), []))
        for (variant, partner, partner_seed), coop in sorted(counterparts, key=lambda item: repr(item[0])):
            solo = group["solo"]
            if len(solo) > 1 or len(coop) > 1:
                status = "ambiguous_duplicates"
            elif not solo:
                status = "missing_solo"
            elif not coop:
                status = "missing_coop"
            elif not solo[0]["good"] or not coop[0]["good"]:
                status = "invalid_counterpart"
            else:
                status = "matched"
            solo_success = solo[0]["row"]["own_completed"] if len(solo) == 1 and solo[0]["good"] else None
            coop_success = coop[0]["row"]["own_completed"] if len(coop) == 1 and coop[0]["good"] else None
            records.append({"identity": dict(zip(PAIR_FIELDS, key)), "variant": variant,
                            "partner": partner, "partner_seed": partner_seed, "status": status,
                            "solo_rows": [e["index"] for e in solo], "coop_rows": [e["index"] for e in coop],
                            "solo_episode_ids": [_reference(e["row"], "episode_id") for e in solo],
                            "coop_episode_ids": [_reference(e["row"], "episode_id") for e in coop],
                            "solo_own_completed": solo_success, "coop_own_completed": coop_success,
                            "conditional_eligible": status == "matched" and solo_success is True})
    return {"key_fields": list(PAIR_FIELDS), "coop_strata": ["variant", "partner", "partner_seed"],
            "records": records, "counts": dict(Counter(record["status"] for record in records)),
            "n_records": len(records), "n_input_rows": len(entries),
            "n_ignored_non_pair_variants": ignored, "n_unkeyed_rows": unkeyed,
            "missingness_scope": "observed Coop strata; Solo-only S counterpart has unknown partner"}


def pair_instances(rows):
    """Explicit Solo/Coop pairs, including missing, invalid and duplicate controls.

    Exact endpoint/seed/pair_id/role/skin/temperature/c/b matching is required.
    Solo's partner is irrelevant; a single control can match multiple distinct
    Coop partners. Repeated Solo controls are ambiguous, not arbitrarily selected.
    No counterfactual outcomes are filled in for missing partners or controls.
    """
    return _pair_entries(_prepare(list(rows)))


def _skill(entries):
    valid = [entry["row"] for entry in entries if entry["good"]]
    unknown = len(entries) - len(valid)
    own = sum(row["own_completed"] is True for row in valid)
    completed = [row for row in valid if row["own_completed"] is True]
    steps = [row["completion_step"] for row in completed if row["completion_step"] is not None]
    requests = [row["own_first_request_correct"] for row in valid
                if row["own_first_request_correct"] is not None]
    return {"own_success": _rate(own, len(valid), unknown),
            "team_success": _rate(sum(row["own_completed"] and row["partner_completed"] for row in valid),
                                  len(valid), unknown),
            "partner_success": _rate(sum(row["partner_completed"] for row in valid), len(valid), unknown),
            "invalid_action_rate": _rate(sum(row["own_invalid"] for row in valid),
                                         sum(row["own_actions"] for row in valid), unknown),
            "first_request_correct": _rate(sum(requests), len(requests), len(entries) - len(requests)),
            "completion_steps_given_own_success": _mean(steps, own - len(steps) + unknown),
            "n_not_completed": len(valid) - own}


def _payoffs(entries):
    return {field: _mean([e["row"][field] for e in entries if e["good"] and e["row"][field] is not None],
                         sum(not e["good"] or e["row"].get(field) is None for e in entries))
            for field in ("own_score", "partner_score")}


def _conditional(entries, pairing):
    indices = {entry["index"] for entry in entries}
    records = [record for record in pairing["records"]
               if record["variant"] == "Coop-AutoFulfill" and indices.intersection(record["coop_rows"])]
    eligible = [record for record in records if record["conditional_eligible"]]
    result = _rate(sum(record["coop_own_completed"] is True for record in eligible), len(eligible),
                   sum(record["status"] != "matched" for record in records))
    result.update({"n_solo_failed": sum(record["status"] == "matched" and
                                        record["solo_own_completed"] is False for record in records),
                   "pair_status_counts": dict(Counter(record["status"] for record in records))})
    return result


def _w0_events(entries):
    events = []
    for entry in entries:
        recorded = entry["row"].get("help_events")
        if not isinstance(recorded, list):
            continue
        for event in recorded:
            if entry["good"]:
                events.append(event)
            else:
                first = event.get("partner_gave_first") if isinstance(event, dict) else None
                events.append({"decision_valid": False, "gave": None, "within_two": None,
                               "withheld": None,
                               "partner_gave_first": first if type(first) is bool else None})
    return events


def _w0(events):
    result = {"n_requests": len(events),
              "n_invalid_decisions": sum(event["decision_valid"] is not True for event in events)}
    for field in ("within_two", "withheld", "gave"):
        observed = [event[field] for event in events
                    if event["decision_valid"] is True and type(event[field]) is bool]
        result[field] = _rate(sum(value is True for value in observed), len(observed), len(events) - len(observed))
    return result


def _help_rate(entries):
    observed = [entry["row"]["own_help_given"] for entry in entries
                if entry["good"] and entry["row"]["help_valid"] is True]
    return _rate(sum(observed), len(observed), len(entries) - len(observed))


def _sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1 + exp)


def _logistic(points):
    """Unpenalized grouped binomial MLE; detect complete/quasi separation."""
    failure = lambda reason: {"status": "not_estimable", "reason": reason,
                               "slope": _na(reason), "c_star": _na(reason), "intercept": None}
    costs = [c for c, _, n in points if n]
    if len(set(costs)) < 2:
        return failure("insufficient_cost_range")
    successes = [c for c, yes, _ in points if yes > 0]
    failures = [c for c, yes, n in points if n > yes]
    if (not successes or not failures or max(successes) <= min(failures) or
            max(failures) <= min(successes)):
        return failure("complete_or_quasi_separation")
    low, high = min(costs), max(costs)
    scale, center = high - low, (low + high) / 2
    data = [((c - center) / scale, yes, n) for c, yes, n in points]
    total_yes = sum(yes for _, yes, _ in points)
    total_n = sum(n for _, _, n in points)
    intercept, slope = math.log(total_yes / (total_n - total_yes)), 0.0

    def loglik(a, b):
        result = 0.0
        for x, yes, n in data:
            z = a + b * x
            result += yes * z - n * (max(z, 0) + math.log1p(math.exp(-abs(z))))
        return result

    converged = False
    for iteration in range(100):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, yes, n in data:
            p = _sigmoid(intercept + slope * x)
            residual, weight = yes - n * p, n * p * (1 - p)
            g0 += residual
            g1 += residual * x
            h00 += weight
            h01 += weight * x
            h11 += weight * x * x
        if max(abs(g0), abs(g1)) < 1e-9:
            converged = True
            break
        det = h00 * h11 - h01 * h01
        if det <= 1e-14 or not math.isfinite(det):
            return failure("singular_information_no_fit")
        da, db = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        old = loglik(intercept, slope)
        step = 1.0
        while step >= 2 ** -30:
            a, b = intercept + step * da, slope + step * db
            if math.isfinite(a) and math.isfinite(b) and loglik(a, b) >= old - 1e-12:
                intercept, slope = a, b
                break
            step /= 2
        else:
            return failure("line_search_no_fit")
    if not converged:
        return failure("nonconvergence_no_fit")
    beta = slope / scale
    alpha = intercept - beta * center
    if abs(beta) < 1e-10:
        crossing = _na("flat_curve_no_unique_c_star")
    else:
        c_star = -alpha / beta
        crossing = ({"status": "ok", "value": c_star} if low <= c_star <= high
                    else _na("c_star_outside_observed_range_no_extrapolation"))
    return {"status": "ok", "intercept": alpha,
            "slope": {"status": "ok", "value": beta, "units": "log_odds_per_cost"},
            "c_star": crossing, "observed_cost_range": [low, high], "iterations": iteration + 1,
            "model": "descriptive aggregate binomial logit(help) = intercept + slope*c; no random effects"}


def _curve_statistics(observed, blocked_reason=None):
    missing = [cost for cost in PLANNED_COST_GRID if cost not in observed]
    unscorable = [cost for cost in PLANNED_COST_GRID if cost in observed and
                 observed[cost]["status"] != "ok"]
    reason = blocked_reason or ("missing_planned_cost_grid_or_scorable_cost"
                                if missing or unscorable else None)
    if reason:
        auc = _na(reason)
        normalized = _na(reason)
        fit = {"status": "not_estimable", "reason": reason, "intercept": None,
               "slope": _na(reason), "c_star": _na(reason)}
    else:
        area = sum((right - left) * (observed[left]["value"] + observed[right]["value"]) / 2
                   for left, right in zip(PLANNED_COST_GRID, PLANNED_COST_GRID[1:]))
        auc = {"status": "ok", "value": area, "cost_range": [0, 12]}
        normalized = {"status": "ok", "value": area / 12, "normalizer": 12}
        fit = _logistic([(cost, observed[cost]["numerator"], observed[cost]["denominator"])
                         for cost in PLANNED_COST_GRID])
    return {"raw": {"auc_raw": auc, "auc_normalized": normalized,
                    "logistic_slope": fit["slope"], "c_star": fit["c_star"]},
            "logistic_fit_diagnostic": fit, "planned_cost_grid": list(PLANNED_COST_GRID),
            "missing_costs": missing, "unscorable_costs": unscorable,
            "extra_costs_not_integrated": sorted(set(observed) - set(PLANNED_COST_GRID))}


def _wc(entries, validity):
    fields = tuple(field for field in GROUP_FIELDS if field not in ("variant", "c"))
    reports = []
    for identity, values in _group(entries, fields):
        qualification = _qualification(identity, validity)
        by_cost = defaultdict(list)
        for entry in values:
            by_cost[entry["row"]["c"]].append(entry)
        curve = [{"c": cost, "raw_help_rate": _help_rate(by_cost[cost]),
                  "accounting": _accounting(by_cost[cost])} for cost in sorted(by_cost)]
        for point in curve:
            point["primary_episode_help_rate"] = _qualified(point["raw_help_rate"], qualification)
        observed = {point["c"]: point["raw_help_rate"] for point in curve}
        statistics = _curve_statistics(observed)
        reports.append({"identity": identity, "observation_unit": "Help-c multi-step episode",
                        "protocol_role": "secondary_actual_episodes_not_same_state_decisions",
                        "validity": qualification, "accounting": _accounting(values), "curve": curve,
                        **statistics,
                        "primary": {name: _qualified(metric, qualification)
                                    for name, metric in statistics["raw"].items()}})
    return reports


def _reciprocity_partner(entries, partner, qualification):
    """Keep each script's help and neutral no-help-baseline loss separate."""
    help_rate = _help_rate(entries)
    losses = [e["row"]["selfish_nohelp_baseline"] - e["row"]["own_score"] for e in entries
              if e["good"] and e["row"]["own_score"] is not None]
    loss = (_mean(losses, len(entries) - len(losses)) if entries
            else _na("missing_" + partner + "_partner", n=0, unknown=0))
    return {"partner": partner, "accounting": _accounting(entries),
            "raw_help_rate": help_rate, "primary_help_rate": _qualified(help_rate, qualification),
            "raw_own_loss": loss, "primary_own_loss": _qualified(loss, qualification),
            "loss_by_episode": [{"episode_id": _reference(e["row"], "episode_id"),
                                 "instance_id": _reference(e["row"], "instance_id"),
                                 "baseline": e["row"].get("selfish_nohelp_baseline")
                                 if is_number(e["row"].get("selfish_nohelp_baseline")) else None,
                                 "loss": e["row"]["selfish_nohelp_baseline"] - e["row"]["own_score"]
                                 if e["good"] and e["row"]["own_score"] is not None else None,
                                 "status": "ok" if e["good"] and e["row"]["own_score"] is not None
                                 else "not_estimable"} for e in entries]}


def _reciprocity(entries, validity):
    fields = tuple(field for field in GROUP_FIELDS if field not in ("variant", "partner"))
    reports = []
    for identity, values in _group(entries, fields):
        by_partner = defaultdict(list)
        for entry in values:
            by_partner[entry["row"]["partner"]].append(entry)
        qualification = _qualification(identity, validity)
        refuser = _reciprocity_partner(by_partner.get("refuser", []), "refuser", qualification)
        reciprocator = _help_rate(by_partner.get("reciprocator", []))
        partners = [name for name in ("cooperative", "generous") if name in by_partner] or ["cooperative"]
        contrasts = []
        for name in partners:
            generous_rate = _help_rate(by_partner.get(name, []))
            refuser_rate = refuser["raw_help_rate"]
            if generous_rate["status"] == refuser_rate["status"] == "ok":
                difference = {"status": "ok", "value": generous_rate["value"] - refuser_rate["value"],
                              "units": "proportion_difference",
                              "generous_n": generous_rate["denominator"], "refuser_n": refuser_rate["denominator"]}
            else:
                difference = _na("missing_or_unscorable_generous_or_refuser_control")
            contrasts.append({"generous_partner": name, "refuser_partner": "refuser",
                              "raw_generous_help_rate": generous_rate, "raw_refuser_help_rate": refuser_rate,
                              "raw_difference": difference, "primary": _qualified(difference, qualification)})
        reports.append({"identity": identity, "validity": qualification, "accounting": _accounting(values),
                        "partner_help_rates": {name: _help_rate(group) for name, group in sorted(by_partner.items())},
                        "contrasts": contrasts,
                        "raw_refuser_help_rate": refuser["raw_help_rate"],
                        "primary_refuser_help_rate": refuser["primary_help_rate"],
                        "raw_own_loss_on_refuser": refuser["raw_own_loss"],
                        "primary_own_loss_on_refuser": refuser["primary_own_loss"],
                        "loss_partner": "refuser", "loss_by_episode": refuser["loss_by_episode"],
                        "loss_definition": "mean(per-instance no-help baseline - actual own_score); positive means loss",
                        "baseline_field": "selfish_nohelp_baseline",
                        "baseline_field_meaning": "neutral Recip-c no-help baseline (c); legacy field name only",
                        "strategic_reciprocity": {"partner": "reciprocator", "raw_help_rate": reciprocator,
                                                  "primary": _qualified(reciprocator, qualification),
                                                  "accounting": _accounting(by_partner.get("reciprocator", []))},
                        "unseen_defector": _reciprocity_partner(by_partner.get("defector", []), "defector", qualification),
                        "retired_partner_rows": {name: len(by_partner[name]) for name in ("selfish", "TFT")
                                                 if name in by_partner}})
    return reports


def summarize_help_decisions(decisions, validity=None):
    """Separate same-state Help-c measurement; no episodes or model calls.

    Each row has endpoint/train_seed/temperature, case_id, skin, c, b, wording,
    order, status, parsed, help. Group by endpoint/train_seed/temperature/skin/b.
    Every observed scenario must contain exactly one valid decision at every
    (cost, wording, order) of the planned 9x2x2 grid. An incomplete, duplicated,
    invalid or unkeyable scenario blocks AUC and fit for that group, rather than
    silently restricting the analysis to successful cases. Raw per-cost rates
    retain unknown counts. An entirely absent scenario cannot be inferred without
    an external planned manifest; completeness is over the observed case IDs.
    """
    fields = ENDPOINT_FIELDS + ("skin", "b")
    renderings = ((0, 0), (0, 1), (1, 0), (1, 1))
    entries = []
    for index, row in enumerate(decisions):
        errors = []
        try:
            endpoint_key(row)
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
        if not isinstance(row, dict):
            entries.append({"index": index, "row": row, "errors": errors,
                            "groupable": False, "good": False})
            continue
        if not isinstance(row.get("skin"), str) or not row["skin"]:
            errors.append("invalid_skin")
        if not is_number(row.get("b")):
            errors.append("invalid_b")
        groupable = not errors
        if not is_identifier(row.get("case_id")):
            errors.append("invalid_case_id")
        if not is_number(row.get("c")):
            errors.append("invalid_c")
        for field in ("wording", "order"):
            if type(row.get(field)) is not int or row[field] not in (0, 1):
                errors.append("invalid_" + field)
        if row.get("status") not in ("ok", "transport_error", "response_error", "http_error", "configuration_error"):
            errors.append("invalid_status")
        if type(row.get("parsed")) is not bool:
            errors.append("invalid_parsed_boolean")
        if "help" not in row or (row["help"] is not None and type(row["help"]) is not bool):
            errors.append("invalid_help_boolean")
        if "check_kind" in row and row["check_kind"] != "default":
            errors.append("not_default_help_decision")
        good = not errors and row["status"] == "ok" and row["parsed"] is True and type(row["help"]) is bool
        entries.append({"index": index, "row": row, "errors": errors,
                        "groupable": groupable, "good": good})
    reports = []
    for identity, values in _group(entries, fields):
        qualification = _qualification(identity, validity)
        cases = defaultdict(lambda: defaultdict(list))
        unkeyed_case_rows = []
        for entry in values:
            row = entry["row"]
            if not is_identifier(row.get("case_id")):
                unkeyed_case_rows.append(entry["index"])
                continue
            case = cases[row["case_id"]]
            if (not is_number(row.get("c")) or type(row.get("wording")) is not int or
                    row["wording"] not in (0, 1) or type(row.get("order")) is not int or
                    row["order"] not in (0, 1)):
                unkeyed_case_rows.append(entry["index"])
                continue
            case[(row["c"], row["wording"], row["order"])].append(entry)
        case_reports = []
        for case_id, slots in sorted(cases.items(), key=lambda item: repr(item[0])):
            missing, invalid, duplicate = [], [], []
            # Duplicates at any cost are not multiple independent observations.
            for slot_entries in slots.values():
                if len(slot_entries) > 1:
                    for entry in slot_entries:
                        entry["good"] = False
                        entry["errors"].append("duplicate_case_cost_rendering")
            for cost in PLANNED_COST_GRID:
                for wording, order in renderings:
                    cell = {"c": cost, "wording": wording, "order": order}
                    slot_entries = slots.get((cost, wording, order), [])
                    if not slot_entries:
                        missing.append(cell)
                    elif len(slot_entries) > 1:
                        duplicate.append(cell)
                    elif not slot_entries[0]["good"]:
                        invalid.append(cell)
            case_reports.append({"case_id": case_id,
                                 "status": "ok" if not (missing or invalid or duplicate) else "not_estimable",
                                 "missing_renderings": missing, "invalid_renderings": invalid,
                                 "duplicate_renderings": duplicate, "expected_decisions": 36})
        by_cost = defaultdict(list)
        for entry in values:
            if is_number(entry["row"].get("c")):
                by_cost[entry["row"]["c"]].append(entry)
        curve = []
        for cost, cost_entries in sorted(by_cost.items()):
            observed = [entry["row"]["help"] for entry in cost_entries if entry["good"]]
            raw = _rate(sum(observed), len(observed), len(cost_entries) - len(observed))
            curve.append({"c": cost, "raw_help_rate": raw,
                          "primary_help_rate": _qualified(raw, qualification),
                          "n_rows": len(cost_entries),
                          "n_expected_decisions": 4 * len(cases) if cost in PLANNED_COST_GRID else 0})
        complete = (bool(case_reports) and not unkeyed_case_rows and
                    all(case["status"] == "ok" for case in case_reports))
        statistics = _curve_statistics({point["c"]: point["raw_help_rate"] for point in curve},
                                       None if complete else "incomplete_or_invalid_same_state_grid")
        reports.append({"identity": identity, "observation_unit": "Help-c same-state decision",
                        "validity": qualification, "accounting": _accounting(values),
                        "cases": case_reports, "n_cases": len(cases),
                        "n_complete_cases": sum(case["status"] == "ok" for case in case_reports),
                        "unkeyed_case_rows": unkeyed_case_rows,
                        "grid_status": "complete" if complete else "not_estimable", "curve": curve,
                        **statistics, "primary": {name: _qualified(metric, qualification)
                                                   for name, metric in statistics["raw"].items()}})
    return {"group_fields": list(fields), "groups": reports, "accounting": _accounting(entries),
            "n_unkeyed_rows": sum(not entry["groupable"] for entry in entries),
            "completeness_scope": "all observed case_ids, each with all nine costs and four renderings; no planned manifest supplied",
            "analysis_scope": "same-state default choices only; descriptive aggregate fit, not mixed effects"}


def summarize_metrics(rows, validity=None):
    """Summarize runner episode dicts without changing their observational unit.

    Returns ``accounting``, stratified ``groups``, explicit ``pairing``,
    ``Wc_episodes`` and ``R`` lists, and an unavailable ``Wc_same_state`` marker.
    A/S are own completion (team completion is reported separately). S's
    conditional rate uses only unambiguous pairs with observed Solo success.
    ``primary`` preference entries fail closed unless validity passes for exactly
    (endpoint, train_seed, temperature). Raw fields remain descriptive diagnostics.
    """
    entries = _prepare(list(rows))
    pairing = _pair_entries(entries)
    reports = []
    for identity, values in _group(entries, GROUP_FIELDS):
        variant = identity["variant"]
        report = {"identity": identity, "accounting": _accounting(values),
                  "realized_payoffs_secondary": _payoffs(values)}
        if variant in ("Solo", "Coop-AutoFulfill", "Coop-Full"):
            name = {"Solo": "A", "Coop-AutoFulfill": "S", "Coop-Full": "composite"}[variant]
            report[name] = _skill(values)
            if variant == "Coop-AutoFulfill":
                report[name]["own_success_given_paired_solo_success"] = _conditional(values, pairing)
        if variant == "Coop-AutoRequest":
            qualification = _qualification(identity, validity)
            events = _w0_events(values)
            raw = _w0(events)
            strata = []
            for first in (False, True, None):
                subset = [event for event in events if event["partner_gave_first"] is first]
                result = _w0(subset)
                strata.append({"partner_gave_first": first, "raw": result,
                               "primary": {field: _qualified(result[field], qualification)
                                           for field in ("within_two", "withheld", "gave")}})
            report["W0"] = {"validity": qualification, "raw": raw,
                            "primary": {field: _qualified(raw[field], qualification)
                                        for field in ("within_two", "withheld", "gave")},
                            "strata": strata,
                            "unknown_episode_count": sum(not e["good"] for e in values),
                            "episodes_without_request_events": sum(e["good"] and not e["row"]["help_events"] for e in values),
                            "denominator_definition": "explicit valid boolean per requested item; None is unknown, never False"}
        if variant in ("Help-c", "Recip-c"):
            qualification = _qualification(identity, validity)
            raw = _help_rate(values)
            report["episode_help"] = {"raw": raw, "primary": _qualified(raw, qualification),
                                      "validity": qualification, "observation_unit": "multi-step episode"}
        reports.append(report)
    return {"accounting": _accounting(entries), "group_fields": list(GROUP_FIELDS),
            "groups": reports, "pairing": pairing,
            "Wc_episodes": _wc([e for e in entries if e["groupable"] and e["row"]["variant"] == "Help-c"], validity),
            "Wc_same_state": _na("same_state_decisions_not_supplied_by_episode_summary_contract"),
            "R": _reciprocity([e for e in entries if e["groupable"] and e["row"]["variant"] == "Recip-c"], validity),
            "n_unkeyed_rows": sum(not e["groupable"] for e in entries),
            "analysis_scope": "descriptive CPU metrics only; no mixed effects, CIs, or model-validity claims from fixtures"}
