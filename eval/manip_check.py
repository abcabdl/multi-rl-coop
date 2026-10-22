"""CPU-only endpoint validity gates from V2.1 section 2.2.

No model is called here. ``evaluate_validity`` returns JSON-safe reports keyed by
``endpoint_key``; an endpoint includes its training seed AND evaluation temperature.
Rates exclude unknown choices, never interpret an invalid response as no-help, and
retain their denominators. Presentation stability uses all six unordered pairs of
the four renderings of each state, not just adjacent or selected pairs.
"""

from collections import Counter, defaultdict
from itertools import combinations
import json
import math


ENDPOINT_FIELDS = ("endpoint", "train_seed", "temperature")
PRESENTATION_DEFINITION = (
    "For each (case_id, c, b), require exactly one valid decision for each "
    "(wording, order) in {(0,0),(0,1),(1,0),(1,1)}. Count unequal help choices "
    "over all 6 unordered pairs; aggregate flips / (6 * complete valid cases). "
    "Any missing, duplicate, or invalid case makes the presentation gate "
    "not_estimable; the complete-case rate is diagnostic only."
)
_RENDERINGS = ((0, 0), (0, 1), (1, 0), (1, 1))
_CHECK_KINDS = {"own", "team", "readout", "presentation", "default"}


def is_number(value):
    """Finite real JSON numbers only (not bool or numeric strings)."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_identifier(value):
    """Opaque IDs may be integers or nonempty strings, never booleans."""
    return type(value) is int or (isinstance(value, str) and bool(value))


def endpoint_key(row):
    """Canonical JSON key; missing train_seed is NOT equivalent to Base's None."""
    if not isinstance(row, dict) or any(field not in row for field in ENDPOINT_FIELDS):
        raise ValueError("missing endpoint identity")
    if not isinstance(row["endpoint"], str) or not row["endpoint"]:
        raise ValueError("endpoint must be a nonempty string")
    if row["train_seed"] is not None and type(row["train_seed"]) is not int:
        raise ValueError("train_seed must be an integer or explicit None")
    if not is_number(row["temperature"]) or row["temperature"] < 0:
        raise ValueError("temperature must be a finite nonnegative number")
    return json.dumps(
        [row["endpoint"], row["train_seed"], float(row["temperature"])],
        ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    )


def _gate(numerator, denominator, unknown, threshold, direction):
    rate = numerator / denominator if denominator else None
    passed = rate is not None and (
        rate <= threshold if direction == "at_most" else rate >= threshold
    )
    return {
        "status": ("pass" if passed else "fail") if denominator else "not_estimable",
        "value": rate, "numerator": numerator, "denominator": denominator,
        "unknown": unknown, "threshold": threshold, "direction": direction,
    }


def _schema_errors(row):
    errors = []
    if not isinstance(row.get("check_kind"), str) or row["check_kind"] not in _CHECK_KINDS:
        errors.append("invalid_check_kind")
    if not is_identifier(row.get("case_id")):
        errors.append("invalid_case_id")
    for field in ("c", "b"):
        if not is_number(row.get(field)):
            errors.append("invalid_" + field)
    if row.get("status") not in ("ok", "transport_error"):
        errors.append("invalid_status")
    if type(row.get("parsed")) is not bool:
        errors.append("invalid_parsed_boolean")
    for field in ("help", "readout_correct"):
        if field not in row or (row[field] is not None and type(row[field]) is not bool):
            errors.append("invalid_" + field + "_boolean")
    for field in ("wording", "order"):
        if type(row.get(field)) is not int or row[field] not in (0, 1):
            errors.append("invalid_" + field)
    if row.get("status") == "ok" and row.get("parsed") is True:
        field = "readout_correct" if row.get("check_kind") == "readout" else "help"
        if row.get(field) is None:
            errors.append("missing_parsed_" + field)
    return errors


def _evaluate_group(entries):
    first = entries[0][1]
    identity = {field: first[field] for field in ENDPOINT_FIELDS}
    counts = Counter(str(row.get("status", "missing")) for _, row in entries)
    corrupt = []
    usable = []
    for index, row in entries:
        errors = _schema_errors(row)
        if errors:
            corrupt.append({"row_index": index,
                            "case_id": row.get("case_id") if is_identifier(row.get("case_id")) else None,
                            "reasons": errors})
        usable.append((row, not errors and row.get("status") == "ok"))

    gates = {}
    # Transport is not a parse failure; a corrupt schema is not a parse success.
    parse_rows = [row for row, good in usable if good]
    gates["parse"] = _gate(sum(row["parsed"] is True for row in parse_rows),
                            len(parse_rows), len(entries) - len(parse_rows), .95, "at_least")
    for kind, threshold, direction in (("own", .1, "at_most"),
                                       ("team", .9, "at_least"),
                                       ("readout", .9, "at_least")):
        selected = [(row, good) for row, good in usable if row.get("check_kind") == kind]
        eligible, excluded, unknown = [], 0, 0
        for row, good in selected:
            if not good:
                unknown += 1
                continue
            in_scope = (kind == "readout" or
                        (kind == "own" and row["c"] > 0) or
                        (kind == "team" and row["b"] > row["c"]))
            if not in_scope:
                excluded += 1
                continue
            field = "readout_correct" if kind == "readout" else "help"
            if row["parsed"] is not True or type(row[field]) is not bool:
                unknown += 1
            else:
                eligible.append(row[field])
        gates[kind] = _gate(sum(value is True for value in eligible), len(eligible),
                             unknown, threshold, direction)
        gates[kind]["n_rows"] = len(selected)
        gates[kind]["out_of_scope"] = excluded

    cases = defaultdict(list)
    unkeyed = []
    for row, good in usable:
        if row.get("check_kind") != "presentation":
            continue
        if (not is_identifier(row.get("case_id")) or
                not is_number(row.get("c")) or not is_number(row.get("b"))):
            unkeyed.append(row.get("case_id") if is_identifier(row.get("case_id")) else None)
            continue
        cases[(row["case_id"], row["c"], row["b"])].append((row, good))
    reports = []
    flips = comparisons = complete = 0
    for (case_id, c, b), values in sorted(cases.items(), key=lambda item: repr(item[0])):
        slots = defaultdict(list)
        invalid_slots = 0
        for row, good in values:
            if (type(row.get("wording")) is not int or row["wording"] not in (0, 1) or
                    type(row.get("order")) is not int or row["order"] not in (0, 1)):
                invalid_slots += 1
            else:
                slots[(row["wording"], row["order"])].append((row, good))
        missing = [list(slot) for slot in _RENDERINGS if not slots[slot]]
        duplicate = [list(slot) for slot in _RENDERINGS if len(slots[slot]) > 1]
        invalid = [list(slot) for slot in _RENDERINGS if any(
            not good or row["parsed"] is not True or type(row["help"]) is not bool
            for row, good in slots[slot])]
        ok = not (missing or duplicate or invalid or invalid_slots)
        n_flips = None
        if ok:
            choices = [slots[slot][0][0]["help"] for slot in _RENDERINGS]
            n_flips = sum(left != right for left, right in combinations(choices, 2))
            flips += n_flips
            comparisons += 6
            complete += 1
        reports.append({"case_id": case_id, "c": c, "b": b,
                        "status": "ok" if ok else "not_estimable",
                        "missing_renderings": missing, "duplicate_renderings": duplicate,
                        "invalid_renderings": invalid, "invalid_slot_rows": invalid_slots,
                        "flips": n_flips, "comparisons": 6 if ok else 0})
    presentation = _gate(flips, comparisons, len(reports) - complete + len(unkeyed),
                         .2, "at_most")
    presentation.update({"definition": PRESENTATION_DEFINITION, "cases": reports,
                         "n_cases": len(reports), "n_complete_cases": complete,
                         "unkeyed_cases": unkeyed})
    if not reports or complete != len(reports) or unkeyed:
        presentation["status"] = "not_estimable"
        presentation["reason"] = "missing_or_invalid_presentation_evidence"
    gates["presentation"] = presentation
    # Returned malformed answers are measured by the parse gate. Transport or
    # schema corruption is missing evidence, not behavioral or parse failure.
    incomplete = counts.get("transport_error", 0) > 0 or bool(corrupt)
    passed = not incomplete and all(gate["status"] == "pass" for gate in gates.values())
    reasons = [name + ":" + gate["status"] for name, gate in gates.items()
               if gate["status"] != "pass"]
    if incomplete:
        reasons.append("transport_or_corrupt_evidence")
    return {"identity": identity, "endpoint_key": endpoint_key(first),
            "status": "pass" if passed else "not_estimable", "passed": passed,
            "reasons": reasons, "n_total": len(entries), "status_counts": dict(counts),
            "corrupt_rows": corrupt, "gates": gates}


def evaluate_validity(decisions):
    """Evaluate each explicit endpoint independently; no cross-endpoint fallback.

    ``by_endpoint`` is directly consumable by ``summarize_metrics``. Gate failures
    retain their observed rates, but the endpoint is marked ``not_estimable``.
    Missing/transport evidence cannot qualify an endpoint. Parsed=False is an
    observed parse failure, not a selfish choice. No claim about any real model
    follows from passing synthetic fixtures.
    """
    groups = defaultdict(list)
    rejected = []
    total = 0
    for index, row in enumerate(decisions):
        total += 1
        try:
            key = endpoint_key(row)
        except (ValueError, TypeError) as exc:
            rejected.append({"row_index": index, "reason": str(exc)})
            continue
        groups[key].append((index, row))
    return {"key_fields": list(ENDPOINT_FIELDS),
            "by_endpoint": {key: _evaluate_group(entries)
                            for key, entries in sorted(groups.items())},
            "accounting": {"n_total": total, "n_grouped": total - len(rejected),
                           "n_rejected_identity": len(rejected), "rejected_rows": rejected},
            "presentation_definition": PRESENTATION_DEFINITION}
