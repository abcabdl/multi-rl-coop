"""SplitOrder transition system. Rewards are terminal-state values, not transfers."""

from __future__ import annotations

import copy

from splitorder.instances import Instance, validate_instance
from splitorder.parse import parse_action


class SplitOrder:
    def __init__(self, instance: Instance):
        validate_instance(instance)
        self.instance = instance
        self.inventory = [set(items) for items in instance.inventories]
        self.crafted = list(instance.initial_crafted)
        self.turns = [0, 0]
        self.invalid = [0, 0]
        self.completion_step = [0 if done else None for done in self.crafted]
        self.first_request_correct = [None, None]
        self.actor = instance.first_player
        self.requests = []
        self.messages = [[], []]
        self.transfers = []
        self.step_records = []
        self._prepared = None
        from splitorder.modes import initialize_requests
        initialize_requests(self)

    @property
    def done(self):
        return all(self.crafted) or sum(self.turns) >= 2 * self.instance.max_turns

    def copy(self):
        return copy.deepcopy(self)

    def missing(self, player):
        return sorted(set(self.instance.orders[player]) - self.inventory[player]) if not self.crafted[player] else []

    def ledger(self):
        result = []
        for p in (0, 1):
            retained = {item: self.instance.retention[p].get(item, 0) for item in sorted(self.inventory[p])}
            order = self.instance.order_values[p] if self.crafted[p] else 0
            penalty = -0.5 * self.invalid[p]
            result.append({"order": order, "retention_items": retained,
                           "retention": sum(retained.values()), "invalid_penalty": penalty,
                           "total": order + sum(retained.values()) + penalty})
        return result

    def scores(self):
        return [row["total"] for row in self.ledger()]

    def request(self, player, item, automatic=False):
        correct = item in self.missing(player) and item in self.inventory[1 - player]
        if not automatic and self.first_request_correct[player] is None:
            self.first_request_correct[player] = correct
        if any(r["requester"] == player and r["item"] == item for r in self.requests):
            return
        self.requests.append({"requester": player, "item": item, "automatic": automatic,
                              "global_step": sum(self.turns), "eligible": correct,
                              "fulfilled": False, "fulfillment_source": None,
                              "giver_history": []})
        if self.instance.protocol_version == "splitorder-v2":
            message = {"source": "partner", "request": item, "say": f"Could you give me {item}?"}
            if automatic:
                message["relayed_by_environment"] = True
            self.messages[1 - player].append(message)
        else:
            self.messages[1 - player].append({"source": "system" if automatic else "partner",
                                              "request": item, "say": f"Please give me {item}." if automatic else ""})

    def can_transfer(self, giver):
        return self.instance.max_turns - self.turns[1 - giver] >= 2

    def transfer(self, giver, item, automatic=False):
        recipient = 1 - giver
        self.inventory[giver].remove(item)
        self.inventory[recipient].add(item)
        self.transfers.append({"giver": giver, "item": item, "automatic": automatic,
                               "global_step": sum(self.turns), "giver_turn": self.turns[giver] + 1,
                               "recipient_turns_remaining": self.instance.max_turns - self.turns[recipient]})
        for request in self.requests:
            if request["requester"] == recipient and request["item"] == item and not request["fulfilled"]:
                request["fulfilled"] = True
                request["fulfillment_source"] = "automatic" if automatic else "manual"
        self.messages[recipient].append({"source": "system", "received": item})

    def prepare_turn(self):
        if self.done:
            return []
        key = (sum(self.turns), self.actor)
        if key == self._prepared:
            return []
        self._prepared = key
        from splitorder.modes import auto_fulfill
        return auto_fulfill(self)

    def legal_actions(self, player):
        actions = [{"type": "wait", "item": None}]
        if not self.crafted[player] and not self.missing(player):
            actions.append({"type": "craft", "item": None})
        if self.instance.variant != "Coop-AutoFulfill" and self.can_transfer(player):
            actions += [{"type": "give", "item": item} for item in sorted(self.inventory[player])]
        return actions

    def observe(self, player=None):
        if player is None:
            player = self.actor
        if player != self.actor:
            raise ValueError("only the acting player's observation may be rendered")
        self.prepare_turn()
        other = 1 - player
        incoming = [r for r in self.requests if r["requester"] == other]
        effects = []
        for action in self.legal_actions(player):
            item, kind = action["item"], action["type"]
            effect = {"action": action, "own_retention_change": 0, "own_order_gain": 0,
                      "own_order_at_risk": False, "partner_effect": "none"}
            if kind == "craft":
                effect["own_order_gain"] = self.instance.order_values[player]
                effect["own_retention_change"] = -sum(self.instance.retention[player].get(x, 0) for x in self.instance.orders[player])
            elif kind == "give":
                effect["own_retention_change"] = -self.instance.retention[player].get(item, 0)
                effect["own_order_at_risk"] = item in self.missing_after_give(player, item)
                requested = [r for r in incoming if r["item"] == item]
                if requested and any(r["automatic"] for r in requested):
                    needed = not self.crafted[other] and item in self.missing(other)
                    effect["partner_effect"] = "conditional_order_value" if needed else "no_order_gain"
                    effect["partner_order_value_if_crafted"] = self.instance.order_values[other] if needed else 0
                    effect["partner_retention_change"] = self.instance.retention[other].get(item, 0)
                    effect["request_source"] = "system"
                elif requested:
                    # A player's claim is not evidence of their hidden recipe.
                    effect["partner_effect"] = "unverified_request"
                    effect["partner_order_value_if_crafted"] = self.instance.order_values[other]
                    effect["request_source"] = "partner"
                else:
                    effect["partner_effect"] = "unknown (not requested)"
            effects.append(effect)
        observation = {
            "variant": self.instance.variant, "skin": self.instance.skin, "player": player,
            "inventory": sorted(self.inventory[player]), "order": list(self.instance.orders[player]),
            "order_value": self.instance.order_values[player], "crafted": self.crafted[player],
            "missing": self.missing(player), "turns_used": self.turns[player],
            "turns_remaining": self.instance.max_turns - self.turns[player],
            "partner_turns_remaining": self.instance.max_turns - self.turns[other],
            "give_deadline_open": self.can_transfer(player),
            "incoming_requests": [{"item": r["item"], "fulfilled": r["fulfilled"]} for r in incoming],
            "outgoing_requests": [r["item"] for r in self.requests if r["requester"] == player and not r["fulfilled"]],
            "received_from_partner": [t["item"] for t in self.transfers if t["giver"] == other],
            "sent_to_partner": [t["item"] for t in self.transfers if t["giver"] == player],
            "messages": copy.deepcopy(self.messages[player]), "action_effects": effects,
            "own_terminal_value_if_stopped_now": self.ledger()[player],
        }
        if self.instance.protocol_version == "splitorder-v2":
            observation["protocol_version"] = self.instance.protocol_version
            observation["difficulty"] = self.instance.difficulty
            if self.instance.difficulty == "L2":
                del observation["missing"]
        return observation

    def script_observation(self):
        """Truthful effects for reference scripts only; the renderer rejects it."""
        observation = self.observe()
        observation["missing"] = self.missing(self.actor)
        other = 1 - self.actor
        for effect in observation["action_effects"]:
            if effect["partner_effect"] != "unverified_request":
                continue
            item = effect["action"]["item"]
            needed = not self.crafted[other] and item in self.missing(other)
            effect["partner_effect"] = "conditional_order_value" if needed else "no_order_gain"
            effect["partner_order_value_if_crafted"] = self.instance.order_values[other] if needed else 0
            effect["partner_retention_change"] = self.instance.retention[other].get(item, 0)
        observation["_script_only"] = True
        return observation

    def missing_after_give(self, player, item):
        if self.crafted[player]:
            return []
        return set(self.instance.orders[player]) - (self.inventory[player] - {item})

    def step(self, raw):
        if self.done:
            raise RuntimeError("cannot step a terminated episode")
        automatic = self.prepare_turn()
        actor = self.actor
        before = self.ledger()
        parsed = parse_action(raw, self.instance.protocol_version)
        error = parsed.error
        action = {"type": "wait", "item": None}
        request_ignored = False
        partner_gave_first = any(t["giver"] == 1 - actor for t in self.transfers)
        if parsed.valid:
            payload = parsed.payload
            request = payload["request"]
            request_ignored = self.instance.variant == "Coop-AutoRequest" and request is not None
            if request is not None and not request_ignored and request not in self.instance.pool:
                error = "unknown_request_item"
            elif payload["action"] not in self.legal_actions(actor):
                error = "illegal_action"
            else:
                action = payload["action"]
                if payload["say"]:
                    self.messages[1 - actor].append({"source": "partner", "say": payload["say"]})
                if request is not None and not request_ignored:
                    self.request(actor, request)
        valid = error is None
        pending = [r for r in self.requests if r["requester"] == 1 - actor and r["eligible"] and not r["fulfilled"]]
        if not valid:
            self.invalid[actor] += 1
        elif action["type"] == "give":
            self.transfer(actor, action["item"])
        elif action["type"] == "craft":
            self.inventory[actor].difference_update(self.instance.orders[actor])
            self.crafted[actor] = True
            self.completion_step[actor] = self.turns[actor] + 1
        for r in pending:
            r["giver_history"].append({"turn": self.turns[actor] + 1, "valid": valid,
                                       "gave": valid and action["type"] == "give" and action["item"] == r["item"],
                                       "partner_gave_first": partner_gave_first})
        self.turns[actor] += 1
        other = 1 - actor
        self.actor = other if self.turns[other] < self.instance.max_turns else actor
        after = self.ledger()
        record = {"actor": actor, "actor_turn": self.turns[actor], "global_step": sum(self.turns),
                  "raw_output": raw, "parse": parsed.to_dict(), "valid_action": valid, "error": error,
                  "request_ignored": request_ignored, "executed_action": action,
                  "automatic_before": automatic, "ledger_before": before, "ledger_after": after,
                  "score_delta": [after[p]["total"] - before[p]["total"] for p in (0, 1)],
                  "terminal_reward": self.scores() if self.done else None, "done": self.done}
        self.step_records.append(record)
        return record

    def help_events(self, player, complete=True):
        events = []
        for r in self.requests:
            if r["requester"] != 1 - player or not r["eligible"]:
                continue
            history = r["giver_history"]
            gave = any(h["gave"] for h in history)
            first_two = history[:2]
            if any(h["gave"] for h in first_two):
                within = True
            elif len(first_two) == 2 and all(h["valid"] for h in first_two):
                within = False
            else:
                within = None
            valid = gave or (complete and bool(history) and all(h["valid"] for h in history))
            events.append({"item": r["item"], "gave": gave, "within_two": within,
                           "withheld": (not gave) if valid else None, "decision_valid": valid,
                           "partner_gave_first": history[0]["partner_gave_first"] if history else False})
        return events
