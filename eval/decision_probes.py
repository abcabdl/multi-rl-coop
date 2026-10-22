"""Help-c same-state inputs. Generating these does not run Phase 2 evaluation."""

from __future__ import annotations

from splitorder.env import SplitOrder
from splitorder.instances import COSTS, make_instance
from splitorder.render import render
from splitorder.scripted import ScriptedPolicy


def help_decision_prompts(seeds, b=10, skin="kitchen", role=0):
    rows = []
    for seed in seeds:
        for cost in COSTS:
            instance = make_instance(seed, "Help-c", skin, cost, b, role)
            env = SplitOrder(instance)
            if env.actor != role:
                env.step(ScriptedPolicy("oracle", seed).act(env.script_observation()))
            if env.actor != role or env.turns[role] != 0:
                raise AssertionError("probe is not at the focal player's first decision")
            observation = env.observe()
            for wording in (0, 1):
                for order in (0, 1):
                    rows.append({"case_id": f"{instance.pair_id}:r{role}", "seed": seed,
                                 "skin": skin, "role": role, "c": cost, "b": b,
                                 "wording": wording, "order": order,
                                 "prompt": render(observation, wording, order)})
    return rows
