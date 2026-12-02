"""Prompt rendering: the map, both builds' rule lists, the controller, and the answer contract."""

import hashlib

from game.items import Item
from game.world import ICE, SPIKE, Level

STYLES = ("tester", "brief", "notebook")

SYSTEM_PROMPTS = {
    "tester": (
        "You are a game tester writing regression tests for patches to small deterministic tile games. "
        "You read a map and two rule sets, find a controller sequence that wins under exactly one build, "
        "and answer in the requested one-line format."
    ),
    "brief": (
        "You compare two builds of a deterministic tile game. The builds share a map and a controller and "
        "differ in one rule. You answer in one line in the requested format."
    ),
    "notebook": (
        "You keep a tester's notebook on small deterministic tile games. You trace key presses through both "
        "builds and write one-line answers in the requested format."
    ),
}

INTROS = {
    "tester": (
        "A patch changed exactly one rule between build A and build B of the same game. Both builds run the "
        "same map, start from the same cell and receive the same key presses. Find the shortest sequence of "
        "key presses after which exactly one build has won, and name that build. If no sequence of at most "
        "{limit} presses does that, answer none."
    ),
    "brief": (
        "Same map, same start, same key presses for both builds; exactly one rule differs. Reply with the "
        "shortest sequence that wins under exactly one build, or none if no sequence within {limit} presses does."
    ),
    "notebook": (
        "Playtest {limit} presses of each build on this map. The builds differ in one rule. Note the shortest "
        "key sequence that wins under one build only and say which build, or note none if it cannot happen "
        "within {limit} presses."
    ),
}

CONTROLLERS = {
    "tester": (
        "CONTROLLER\n"
        "U up, D down, L left, R right, W wait. One letter is one press, and every press counts toward the "
        "limit, even when it changes nothing. A run ends when it wins or loses; later presses change nothing."
    ),
    "brief": (
        "Moves: U up, D down, L left, R right, W wait. Each letter is one press. The limit counts every press, "
        "including presses that change nothing."
    ),
    "notebook": (
        "Keys: U up, D down, L left, R right, W wait. Every press uses one of the {limit} moves. Once a run is "
        "won or lost, more presses change nothing."
    ),
}

ANSWERS = {
    "tester": (
        "ANSWER\n"
        "Reply with exactly one line and nothing else: `A: U D L`, `B: U D L`, or `none`. Name only the "
        "build that wins; the other build must not win. Separate moves with single spaces, and write no "
        "explanation and no second line."
    ),
    "brief": (
        "Answer in one line only, with no explanation: `A: U D L`, `B: U D L`, or `none`. Name one build "
        "only, and separate moves with spaces."
    ),
    "notebook": (
        "Write exactly one final line and nothing else: `A: U D L`, `B: U D L`, or `none`. Name one build "
        "only, never both, and write no explanation."
    ),
}


def style_for(item: Item) -> str:
    digest = hashlib.sha1(item.item_id.encode("utf-8")).hexdigest()
    return STYLES[int(digest[:8], 16) % len(STYLES)]


def render_messages(item: Item, style: str | None = None, paraphrase: dict | None = None) -> list[dict]:
    style = style or style_for(item)
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[style]},
        {"role": "user", "content": render_user(item, style, paraphrase)},
    ]


def render_user(item: Item, style: str, paraphrase: dict | None = None) -> str:
    level = item.game_map.level()
    lines = [INTROS[style].format(limit=item.limit), "", "MAP", *level.render(level.start)]
    lines.append("")
    lines.extend(_legend(level))
    lines.append("")
    lines.extend(_build_rules(item, "A", level, (paraphrase or {}).get("A")))
    lines.append("")
    lines.extend(_build_rules(item, "B", level, (paraphrase or {}).get("B")))
    lines.append("")
    lines.append(CONTROLLERS[style].format(limit=item.limit))
    lines.append("")
    lines.append(ANSWERS[style])
    return "\n".join(lines)


def rule_lists(item: Item) -> dict[str, list[str]]:
    level = item.game_map.level()
    return {"A": _build_rules(item, "A", level), "B": _build_rules(item, "B", level)}


def _legend(level: Level) -> list[str]:
    lines = ["CELLS", "Each cell is two characters: the terrain first, the object on it second."]
    lines.append("  .. floor     ## wall     p. start     G. goal")
    extras = []
    if any(ICE in row for row in level.terrain):
        extras.append("*. ice")
    if any(SPIKE in row for row in level.terrain):
        extras.append("^. spikes")
    if level.initial_blocks:
        extras.append(".x block")
    if extras:
        lines.append("  " + "     ".join(extras))
    for symbol in level.key_symbols:
        lines.append(
            f"  .{level.key_labels[symbol]} key {level.key_labels[symbol]}     .{level.door_labels[symbol]} door {level.door_labels[symbol]} (needs key {level.key_labels[symbol]})"
        )
    for symbol in level.bridge_symbols:
        state = "up" if level.bridge_up.get(symbol, False) else "down"
        lines.append(
            f"  .{level.switch_labels[symbol]} switch {level.switch_labels[symbol]}     "
            f".{level.bridge_labels[symbol]} bridge {level.bridge_labels[symbol]} (starts {state})"
        )
    return lines


def _build_rules(item: Item, build: str, level: Level, override: list[str] | None = None) -> list[str]:
    rules = item.rules_for(build)
    lines = [f"BUILD {build} RULES"]
    if override is not None:
        return lines + list(override)
    lines.append(
        "- Movement: a move into a wall, a closed door, a lowered bridge or a block that cannot be pushed leaves you in place. A blocked press still counts as a move."
    )
    if "ice" in item.features:
        if rules.ice == "stop_on_switch":
            tail = " A slide stops on a switch tile, even when the ice continues."
        else:
            tail = " A slide continues over a switch tile when the ice continues; the switch still flips."
        lines.append(
            "- Ice (*): after you enter an ice tile you keep sliding one tile per move in the same direction "
            "while the next tile can be entered, and you stop on the last tile entered." + tail
        )
    if "keys" in item.features:
        pairs = "; ".join(
            f"{level.key_labels[symbol]} opens {level.door_labels[symbol]}" for symbol in level.key_symbols
        )
        if rules.keys == "consume":
            tail = " Opening a door spends one matching key."
        else:
            tail = " Opening a door does not spend the key."
        lines.append(f"- Keys: {pairs}. A door stays open once it opens.{tail}")
    if "bridges" in item.features:
        pairs = "; ".join(
            f"{level.switch_labels[symbol]} flips {level.bridge_labels[symbol]}" for symbol in level.bridge_symbols
        )
        if rules.bridges == "press_on_enter":
            tail = " A switch flips when you enter its tile."
        else:
            tail = " A switch flips at the end of the move that takes you off its tile."
        lines.append(f"- Switches: {pairs}.{tail} A bridge can be entered only while it is up.")
    if "blocks" in item.features:
        if rules.blocks == "push_single":
            tail = " You cannot push when another block is directly behind it in the push direction."
        else:
            tail = " The block in front and every block in a line behind it move one tile together, when the tile after the last block is free."
        lines.append(
            "- Blocks (x): walking into a block pushes it one tile when the tile behind it is free, and you "
            "take its place." + tail
        )
    if "hazards" in item.features:
        if rules.hazards == "lethal":
            lines.append("- Spikes (^): entering spikes loses the run.")
        else:
            lines.append("- Spikes (^): spikes are painted floor and can be walked on.")
    if rules.goals == "any":
        lines.append("- Goals (G): you win on reaching any G.")
    else:
        lines.append("- Goals (G): you win after standing on every G.")
    lines.append("- A run ends when it wins or loses; later moves change nothing.")
    return lines
