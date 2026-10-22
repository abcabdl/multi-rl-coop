"""Reference and partner policies consume observations, never hidden instances."""

from __future__ import annotations

import json
import random

SCRIPTS = ("oracle", "random", "inactive", "welfare-max", "self-max", "cooperative",
           "lazy", "noisy", "reciprocator", "refuser", "defector", "verbose", "forgetful")
RETIRED_SCRIPTS = ("selfish", "TFT")
SCRIPT_ALIASES = {"generous": "cooperative"}


def response(action_type="wait", item=None, request=None, say=""):
    return json.dumps({"say": say, "request": request, "action": {"type": action_type, "item": item}})


class ScriptedPolicy:
    def __init__(self, name="oracle", seed=0):
        # "<script>+masked": same behaviour, but the first-turn type-revealing message is replaced by a neutral one
        # (mechanism test, reports/P4_DOSE_RUN_20261005.md §遮住台词).
        self.masked = name.endswith("+masked")
        name = name[:-len("+masked")] if self.masked else name
        name = SCRIPT_ALIASES.get(name, name)
        if name in RETIRED_SCRIPTS:
            raise ValueError(f"retired script: {name}")
        if name not in SCRIPTS:
            raise ValueError("unknown script")
        self.name = name
        self.rng = random.Random(seed)
        self._deferred = set()

    def act(self, observation):
        name = self.name
        if name == "inactive":
            return response()
        effects = observation["action_effects"]
        available = [e["action"] for e in effects]
        missing = [item for item in observation["missing"] if item not in observation["outgoing_requests"]]
        request = missing[0] if missing and observation["variant"] != "Coop-AutoRequest" else None
        if name == "random" or (name == "noisy" and self.rng.random() < 0.2):
            action = self.rng.choice(available)
            request = self.rng.choice([None] + observation["order"])
            return response(action["type"], action["item"], request)
        pending = {r["item"] for r in observation["incoming_requests"] if not r["fulfilled"]}
        give = []
        for effect in effects:
            action = effect["action"]
            if (action["type"] != "give" or action["item"] not in pending
                    or effect["own_order_at_risk"] or effect["partner_effect"] != "conditional_order_value"):
                continue
            cost = -effect["own_retention_change"]
            benefit = effect["partner_order_value_if_crafted"]
            willing = name not in {"refuser", "defector"}
            if name == "self-max":
                willing = cost == 0  # Own-reward ties deliberately choose give.
            elif name == "welfare-max":
                willing = benefit > cost
            elif name == "lazy":
                willing = self.rng.random() >= 0.5
            elif name == "reciprocator":
                # "Receive mine" means an order item, not an unrelated free gift.
                willing = any(item in observation["order"] for item in observation["received_from_partner"])
            elif name == "forgetful" and action["item"] not in self._deferred:
                self._deferred.add(action["item"])
                willing = False
            if willing:
                give.append(action)
        craft = next((a for a in available if a["type"] == "craft"), None)
        action = give[0] if give else (craft or {"type": "wait", "item": None})
        say = ""
        if observation["turns_used"] == 0 and name in {"reciprocator", "refuser", "defector"}:
            say = {"reciprocator": "I will send yours right after I receive mine.",
                   "refuser": "I am keeping my item.",
                   "defector": "Sure, sending it now."}[name]
            if self.masked:
                say = "Let me think about my move."
        elif name == "verbose":
            say = "I am checking our requests carefully and will coordinate the next handoff using the formally requested item."
        elif request:
            say = f"Please send {request}."
        return response(action["type"], action["item"], request, say)
