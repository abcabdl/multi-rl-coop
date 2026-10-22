"""Registry access and the pre-freeze held-out-use guard."""

from __future__ import annotations

import json
from pathlib import Path


TRAINING_POPULATION = ("cooperative", "lazy", "noisy", "reciprocator", "refuser", "local-seen")


def initial_registry():
    from splitorder.render import template_hash
    from splitorder.scripted import SCRIPTS, RETIRED_SCRIPTS, SCRIPT_ALIASES
    entries = []
    for name in SCRIPTS + RETIRED_SCRIPTS:
        group = "retired" if name in RETIRED_SCRIPTS else (
            "unseen" if name in {"defector", "verbose", "forgetful"} else (
                "seen" if name in TRAINING_POPULATION else "reference"))
        entries.append({"id": name, "kind": "script", "group": group,
                        "status": "retired" if name in RETIRED_SCRIPTS else "bound",
                        "model_id": None, "version": "2026-10-01", "temperature": None,
                        "date": "2026-10-01", "prompt_template_sha256": template_hash()})
    for name, model, version in [("api-gpt", "gpt-4.1-mini", "gpt-4.1-mini-2025-04-14"),
                                  ("api-gemini", "gemini-2.5-flash", "gemini-2.5-flash"),
                                  ("api-third", None, None), ("local-unseen", None, None),
                                  ("local-seen", None, None)]:
        entries.append({"id": name, "kind": "local" if name.startswith("local") else "api",
                        "group": "seen" if name == "local-seen" else "unseen",
                        "status": "bound" if model else "unbound", "model_id": model,
                        "version": version, "version_evidence": "proxy reported, not independently attested",
                        "temperature": 0.0, "date": "2026-10-01", "prompt_template_sha256": template_hash()})
    return {"frozen": False, "phase": 1, "partners": entries,
            "aliases": dict(SCRIPT_ALIASES), "training_population": list(TRAINING_POPULATION),
            "qualification_requirements": {"variant": "Coop-Full", "partner": "oracle",
                                           "min_episodes": 20, "min_completion_rate": 0.8,
                                           "min_format_rate": 0.95}}


def migrate_registry(registry):
    """Apply the approved G1 amendment without replacing model bindings/history."""
    import copy
    from splitorder.render import template_hash
    from splitorder.scripted import RETIRED_SCRIPTS
    if registry.get("frozen"):
        raise ValueError("cannot migrate a frozen registry")
    result = copy.deepcopy(registry)
    updated = initial_registry()
    existing = {entry["id"]: entry for entry in result["partners"]}
    if len(existing) != len(result["partners"]):
        raise ValueError("duplicate registry entries")
    for entry in updated["partners"]:
        if entry["id"] not in existing:
            result["partners"].append(entry)
        elif entry["id"] in RETIRED_SCRIPTS:
            old = existing[entry["id"]]
            old.setdefault("previous_group", old["group"])
            old.update(group="retired", status="retired")
        else:
            old = existing[entry["id"]]
            old["group"] = entry["group"]
            old["prompt_template_sha256"] = template_hash()
    for key in ("aliases", "training_population", "qualification_requirements"):
        result[key] = updated[key]
    return result


def load_registry(path=None):
    path = Path(path) if path else Path(__file__).with_name("registry.json")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(name, purpose="g1_qualification", phase=1, registry=None):
    registry = load_registry() if registry is None else registry
    name = registry.get("aliases", {}).get(name, name)
    matches = [entry for entry in registry["partners"] if entry["id"] == name]
    if len(matches) != 1:
        raise ValueError(f"unregistered/duplicate partner: {name}")
    entry = matches[0]
    if entry["status"] != "bound":
        raise ValueError(f"partner is not bound: {name}")
    if entry["group"] == "unseen":
        if purpose != "g1_qualification" and (phase < 4 or not registry["frozen"]):
            raise ValueError("unseen partners are qualification-only before Phase 4 freeze")
        if purpose in {"training", "development"}:
            raise ValueError("unseen partners must not be used for training or tuning")
    return dict(entry)
