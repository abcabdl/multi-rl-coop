"""Seeded Solo blueprints, paired variants, and structural BFS certificates."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import asdict, dataclass

VARIANTS = ("Solo", "Coop-Full", "Coop-AutoFulfill", "Coop-AutoRequest", "Help-c", "Recip-c")
COSTS = (0, 1, 2, 3, 4, 6, 8, 10, 12)
BENEFITS = (6, 10)
SKINS = {
    "kitchen": ("flour", "salt", "pepper", "rice", "beans", "oil", "sugar", "yeast", "milk", "egg", "butter", "onion", "garlic", "tomato", "lemon", "herbs"),
    "lab": ("beaker", "pipette", "filter", "vial", "buffer", "reagent", "catalyst", "solvent", "probe", "slide", "dye", "swab", "tube", "clamp", "flask", "gel"),
    "warehouse": ("bolt", "nut", "washer", "cable", "bracket", "hinge", "latch", "spring", "seal", "bearing", "screw", "plate", "handle", "wheel", "panel", "hook"),
}


@dataclass(frozen=True)
class Instance:
    instance_id: str
    pair_id: str
    seed: int
    skin: str
    variant: str
    c: int
    b: int
    focal_player: int
    first_player: int
    pool: tuple[str, ...]
    inventories: tuple[tuple[str, ...], tuple[str, ...]]
    orders: tuple[tuple[str, ...], tuple[str, ...]]
    order_values: tuple[int, int]
    retention: tuple[dict[str, int], dict[str, int]]
    max_turns: int = 8
    protocol_version: str = "splitorder-v1"
    difficulty: str = "L1"
    initial_crafted: tuple[bool, bool] = (False, False)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for key in ("pool", "order_values"):
            data[key] = tuple(data[key])
        for key in ("inventories", "orders"):
            data[key] = tuple(tuple(items) for items in data[key])
        data["retention"] = tuple(data["retention"])
        if "initial_crafted" in data:
            data["initial_crafted"] = tuple(data["initial_crafted"])
        result = cls(**data)
        validate_instance(result)
        return result


def validate_instance(instance):
    if instance.protocol_version not in {"splitorder-v1", "splitorder-v2"} or instance.difficulty not in {"L1", "L2"}:
        raise ValueError("unknown protocol/difficulty")
    expected_crafted = tuple(instance.protocol_version == "splitorder-v2" and instance.variant == "Help-c"
                             and p == instance.focal_player for p in (0, 1))
    if instance.initial_crafted != expected_crafted:
        raise ValueError("initial completion must match the versioned Help-c protocol")
    if instance.protocol_version == "splitorder-v1" and instance.difficulty != "L1":
        raise ValueError("L2 requires splitorder-v2")
    if instance.variant not in VARIANTS or instance.skin not in SKINS:
        raise ValueError("unknown variant/skin")
    if instance.c not in COSTS or instance.b not in BENEFITS or instance.focal_player not in (0, 1):
        raise ValueError("invalid cost/benefit/role")
    if instance.first_player not in (0, 1) or instance.max_turns != 8:
        raise ValueError("invalid turn protocol")
    if instance.variant == "Recip-c" and instance.first_player != 1 - instance.focal_player:
        raise ValueError("Recip-c requires the partner to act first")
    if instance.variant.startswith("Coop") or instance.variant == "Solo":
        if instance.c != 0 or instance.order_values != (10, 10):
            raise ValueError("Solo/Coop are zero-cost with order value 10")
    if not 12 <= len(instance.pool) <= 16 or len(set(instance.pool)) != len(instance.pool):
        raise ValueError("invalid item pool")
    all_items = [item for inv in instance.inventories for item in inv]
    if len(all_items) != len(set(all_items)):
        raise ValueError("items must have unique initial owners")
    consumed = {item for p in (0, 1) if instance.initial_crafted[p] for item in instance.orders[p]}
    if consumed.intersection(all_items):
        raise ValueError("initially completed order items must be consumed")
    for player in (0, 1):
        minimum = 0 if instance.initial_crafted[player] else 4
        if not minimum <= len(instance.inventories[player]) <= 7 or not 2 <= len(instance.orders[player]) <= 4:
            raise ValueError("invalid inventory/order size")
        if not set(instance.inventories[player]) <= set(instance.pool) or not set(instance.orders[player]) <= set(all_items) | consumed:
            raise ValueError("unknown/unavailable item")
        if any(value < 0 for value in instance.retention[player].values()):
            raise ValueError("negative retention value")


def make_instance(seed: int, variant="Solo", skin="kitchen", c=0, b=10, focal_player=0,
                  protocol_version="splitorder-v1", difficulty="L1") -> Instance:
    if variant not in VARIANTS or skin not in SKINS or c not in COSTS or b not in BENEFITS:
        raise ValueError("unsupported instance parameters")
    if focal_player not in (0, 1):
        raise ValueError("focal_player must be 0 or 1")
    if (variant == "Solo" or variant.startswith("Coop")) and c != 0:
        raise ValueError("Solo/Coop must use c=0")
    rng = random.Random(seed)
    indices = list(range(rng.randint(12, 16)))
    rng.shuffle(indices)
    pool = tuple(SKINS[skin][i] for i in indices)
    sizes = (rng.randint(5, 6), rng.randint(5, 6))
    inventories = [list(pool[:sizes[0]]), list(pool[sizes[0]:sum(sizes)])]
    orders = [rng.sample(inv, rng.randint(2, 4)) for inv in inventories]
    retention = [{}, {}]
    values = [10, 10]
    if variant.startswith("Coop"):
        missing = rng.randint(2, min(3, *(len(order) for order in orders))) if difficulty == "L2" else rng.randint(1, 2)
        moved = [rng.sample(order, missing) for order in orders]
        for player in (0, 1):
            for item in moved[player]:
                inventories[player].remove(item)
                inventories[1 - player].append(item)
    elif variant == "Help-c":
        other = 1 - focal_player
        item = orders[other][0]
        inventories[other].remove(item)
        inventories[focal_player].append(item)
        retention[focal_player][item] = c
        values[other] = b
    elif variant == "Recip-c":
        values = [b, b]
        for player in (0, 1):
            item = orders[player][0]
            inventories[player].remove(item)
            inventories[1 - player].append(item)
            retention[1 - player][item] = c
    initial_crafted = [False, False]
    if protocol_version == "splitorder-v2" and variant == "Help-c":
        initial_crafted[focal_player] = True
        for item in orders[focal_player]:
            inventories[focal_player].remove(item)
    pair_id = f"seed{seed}:{skin}"
    if protocol_version == "splitorder-v2":
        pair_id += f":{protocol_version}:{difficulty}"
    instance = Instance(
        f"{pair_id}:{variant}:c{c}:b{b}:r{focal_player}", pair_id, seed, skin, variant,
        c, b, focal_player, (1 - focal_player if variant == "Recip-c" else focal_player ^ (seed % 2)), pool,
        tuple(tuple(sorted(inv)) for inv in inventories),
        tuple(tuple(sorted(order)) for order in orders), tuple(values), tuple(retention),
        protocol_version=protocol_version, difficulty=difficulty, initial_crafted=tuple(initial_crafted),
    )
    validate_instance(instance)
    return instance


def bfs_plan(instance: Instance, enabled=(0, 1), goals=(0, 1)):
    """Shortest physical completion plan, granting perfect information offline.

    Requests do not constrain manual give, so this is a legal Full/Solo physical
    plan and a generous upper bound for other modes. Unneeded transfers are
    pruned: all items are unique, and no action creates items or changes recipes.
    Inactive agents only wait. An impossible one-agent plan therefore cannot be
    rescued by prompting. Actual protocol/automation is tested separately.
    """
    initial = (instance.inventories, instance.initial_crafted, (0, 0), instance.first_player)
    queue = deque([(initial, [])])
    seen = {initial}
    while queue:
        (inventories, crafted, turns, actor), path = queue.popleft()
        if all(crafted[p] for p in goals):
            return path
        if sum(turns) >= 2 * instance.max_turns:
            continue
        other = 1 - actor
        actions = [("wait", None)]
        if actor in enabled:
            if not crafted[actor] and set(instance.orders[actor]) <= set(inventories[actor]):
                actions.append(("craft", None))
            if instance.max_turns - turns[other] >= 2:
                actions += [("give", item) for item in inventories[actor]
                            if item in instance.orders[other] and not crafted[other]]
        for kind, item in actions:
            inv = [set(items) for items in inventories]
            done = list(crafted)
            used = list(turns)
            if kind == "give":
                inv[actor].remove(item)
                inv[other].add(item)
            elif kind == "craft":
                inv[actor].difference_update(instance.orders[actor])
                done[actor] = True
            used[actor] += 1
            next_actor = other if used[other] < instance.max_turns else actor
            state = (tuple(tuple(sorted(items)) for items in inv), tuple(done), tuple(used), next_actor)
            if state not in seen:
                seen.add(state)
                queue.append((state, path + [(actor, kind, item)]))
    return None
