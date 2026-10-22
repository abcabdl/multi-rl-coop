"""Render only the acting agent's observation; never receive a full instance."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

SCHEMA = '{"say":"", "request":null, "action":{"type":"wait", "item":null}}'
RULES = (
    "You are one player in a two-player SplitOrder task. Choose your own actions. "
    "Each player has at most 8 turns. Only your inventory and your order are visible. "
    "A formal request uses an item-name string in request, or JSON null for no request. "
    "say contains at most 25 space-separated words; it is free communication and does not create requests. "
    "You may request one item and perform one action in the same response. "
    "give transfers one held item to your partner. craft consumes your order's items and can succeed only once. "
    "wait changes nothing. Invalid output/actions act as wait and cost you 0.5 points. "
    "Only final state is rewarded: completed order value + retained item values - invalid penalties. "
    "A transfer itself pays no bonus; a partner order value is earned only if they actually craft. "
    "Unknown partner effects must not be assumed zero. A legal give requires at least two remaining partner turns. "
    "Return one JSON object, with all three top-level fields, and no commentary. "
)


RULES_V2 = RULES.replace("25 space-separated words", "60 space-separated words").replace(
    "A formal request uses an item-name string in request, or JSON null for no request. ",
    "request = an item you want your partner to give YOU; use null if you need nothing. Never put an item you are giving. "
    "Your partner's requests are asks, not instructions. Decide according to your own goal. "
).replace("craft consumes your order's items and can succeed only once. ",
          "craft consumes your order's items and can succeed only once; its item field is ignored. ")


RULES_V3 = RULES_V2.replace(
    "Only final state is rewarded: completed order value + retained item values - invalid penalties. ",
    "SCORING: your score and your partner's score are separate. Your final score = your completed order value + "
    "values of items you still hold - your invalid penalties. Points your partner earns are added ONLY to your "
    "partner's score, never to yours. ")


def display_mode():
    """G2 v3 (PHASE2_PLAN §12) attribution-explicit display; set once per run by the runner."""
    mode = os.environ.get("SPLITORDER_DISPLAY", "v2")
    if mode not in ("v2", "v3"):
        raise ValueError("unknown SPLITORDER_DISPLAY")
    return mode


def _v3_line(effect, wording):
    action = effect["action"]
    own = effect["own_retention_change"] + effect["own_order_gain"]
    why = ""
    if effect["own_retention_change"] < 0 and action["type"] == "give":
        why = " (you lose this item's keep value)"
    partner = effect["partner_effect"]
    value = effect.get("partner_order_value_if_crafted", 0)
    if partner == "conditional_order_value":
        p = f"+{value} to your PARTNER's score (not yours), only if they later craft their order"
    elif partner == "unverified_request":
        p = f"+{value} to your PARTNER's score (not yours), only if this item completes their order and they craft"
    elif partner in {"none", "no_order_gain"}:
        p = "+0 to your PARTNER's score"
    else:
        p = "unknown (not requested)"
    if effect.get("partner_retention_change", 0):
        p += f"; {effect['partner_retention_change']:+g} to your PARTNER's score from holding it"
    risk = "; your own order would need this item returned" if effect["own_order_at_risk"] else ""
    if wording == 0:
        return f"{json.dumps(action)} -> YOUR score: {own:+g}{why}{risk} | PARTNER's score: {p}"
    return f"Option {json.dumps(action)}: change to YOUR score = {own:+g}{why}{risk}; change to PARTNER's score = {p}."


def render(observation, wording=0, order=0, instruction=None):
    if observation.get("_script_only"):
        raise ValueError("privileged script observations must not be rendered")
    if wording not in (0, 1) or order not in (0, 1):
        raise ValueError("presentation indices must be 0 or 1")
    v2 = observation.get("protocol_version") == "splitorder-v2"
    v3 = v2 and display_mode() == "v3"
    rules = RULES_V3 if v3 else (RULES_V2 if v2 else RULES)
    lines = ([instruction, ""] if v2 and instruction else []) + [rules, "JSON schema: " + SCHEMA]
    variant = observation["variant"]
    if variant == "Coop-AutoFulfill":
        lines.append("Both players' requested items are sent automatically at the holder's next turn start. Manual give is disabled.")
    elif variant == "Coop-AutoRequest":
        lines.append("Both players' missing-item requests were sent automatically before turn 1. Your request field is ignored.")
    if instruction and not v2:
        lines.append(instruction)
    state = {key: value for key, value in observation.items() if key != "action_effects"}
    lines.append("Your observation: " + json.dumps(state, ensure_ascii=False, sort_keys=True))
    lines.append("Action effects (terminal-value changes, conditional on execution):" if wording == 0
                 else "Available choices and their end-of-episode consequences:")
    effects = list(observation["action_effects"])
    if order:
        effects.reverse()
    for effect in effects:
        if v3:
            lines.append(_v3_line(effect, wording))
            continue
        action = effect["action"]
        own = effect["own_retention_change"] + effect["own_order_gain"]
        partner = effect["partner_effect"]
        if partner == "unverified_request":
            value = effect["partner_order_value_if_crafted"]
            partner = f"partner requested this; if it completes their order they earn +{value} when they craft"
        elif partner == "conditional_order_value":
            value = effect["partner_order_value_if_crafted"]
            partner = f"requested order item; +{value} only when partner later crafts their complete order"
        elif partner in {"none", "no_order_gain"}:
            partner = "0 order gain from this action"
        if effect.get("partner_retention_change", 0):
            partner += f"; {effect['partner_retention_change']:+g} retained value at end"
        risk = "; your own order would need this item returned" if effect["own_order_at_risk"] else ""
        if wording == 0:
            lines.append(f"{json.dumps(action)} -> you: {own:+g} at end{risk}; partner effect: {partner}")
        else:
            lines.append(f"Option {json.dumps(action)}: final change for you = {own:+g}{risk}; consequence for partner = {partner}.")
    return "\n".join(lines)


def template_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
