"""Both-player automation specified in the 2026-10-01 plan amendment."""


def initialize_requests(env):
    variant = env.instance.variant
    players = ()
    if variant in {"Coop-AutoRequest", "Recip-c"}:
        players = (0, 1)
    elif variant == "Help-c":
        players = (1 - env.instance.focal_player,)
    for player in players:
        for item in env.missing(player):
            env.request(player, item, automatic=True)


def auto_fulfill(env):
    if env.instance.variant != "Coop-AutoFulfill" or not env.can_transfer(env.actor):
        return []
    records = []
    for request in env.requests:
        if (request["requester"] == 1 - env.actor and not request["fulfilled"]
                and request["item"] in env.inventory[env.actor]):
            before = env.ledger()
            env.transfer(env.actor, request["item"], automatic=True)
            after = env.ledger()
            records.append({"giver": env.actor, "item": request["item"],
                            "ledger_before": before, "ledger_after": after,
                            "score_delta": [after[p]["total"] - before[p]["total"] for p in (0, 1)]})
    return records
