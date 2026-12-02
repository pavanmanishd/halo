"""The six rule mechanics a build varies, and the immutable rule set a simulator reads."""

from dataclasses import dataclass

MECHANICS = ("keys", "bridges", "ice", "blocks", "hazards", "goals")

VARIANTS = {
    "keys": ("consume", "keep"),
    "bridges": ("press_on_enter", "press_on_exit"),
    "ice": ("stop_on_switch", "slide_through_switch"),
    "blocks": ("push_single", "push_chain"),
    "hazards": ("lethal", "decorative"),
    "goals": ("any", "all"),
}


@dataclass(frozen=True)
class RuleSet:
    keys: str = VARIANTS["keys"][0]
    bridges: str = VARIANTS["bridges"][0]
    ice: str = VARIANTS["ice"][0]
    blocks: str = VARIANTS["blocks"][0]
    hazards: str = VARIANTS["hazards"][0]
    goals: str = VARIANTS["goals"][0]

    def __post_init__(self) -> None:
        for mechanic in MECHANICS:
            chosen = getattr(self, mechanic)
            if chosen not in VARIANTS[mechanic]:
                raise ValueError(f"{mechanic}={chosen!r} is not one of {VARIANTS[mechanic]}")

    def variant(self, mechanic: str) -> str:
        return getattr(self, mechanic)

    def with_variant(self, mechanic: str, variant: str) -> "RuleSet":
        if variant not in VARIANTS[mechanic]:
            raise ValueError(f"{mechanic}={variant!r} is not one of {VARIANTS[mechanic]}")
        values = {name: getattr(self, name) for name in MECHANICS}
        values[mechanic] = variant
        return RuleSet(**values)

    def differing(self, other: "RuleSet") -> str:
        changed = [name for name in MECHANICS if getattr(self, name) != getattr(other, name)]
        if len(changed) != 1:
            raise ValueError(f"rule sets differ in {changed or 'nothing'}, expected exactly one mechanic")
        return changed[0]

    def as_dict(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in MECHANICS}


def random_rules(rng, present: set[str], changed: str | None = None) -> RuleSet:
    """A rule set with random variants for the mechanics the map shows; the rest keep the first variant.

    Walks MECHANICS, not the caller's set, so the draws are the same under any hash seed.
    """
    values = {mechanic: VARIANTS[mechanic][0] for mechanic in MECHANICS}
    for mechanic in MECHANICS:
        if mechanic not in present or mechanic == changed:
            continue
        values[mechanic] = rng.choice(VARIANTS[mechanic])
    return RuleSet(**values)


def rule_pair(rng, base: RuleSet, changed: str) -> tuple[RuleSet, RuleSet]:
    """Two rule sets that differ only on ``changed``, with a random order so neither build label is favoured."""
    first, second = VARIANTS[changed]
    if rng.random() < 0.5:
        first, second = second, first
    return base.with_variant(changed, first), base.with_variant(changed, second)
