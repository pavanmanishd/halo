"""The rule set and its variants."""

import random

import pytest
from game.rules import MECHANICS, VARIANTS, RuleSet, random_rules, rule_pair


def test_defaults_are_valid_and_complete():
    rules = RuleSet()
    assert set(rules.as_dict()) == set(MECHANICS)
    for mechanic in MECHANICS:
        assert rules.variant(mechanic) in VARIANTS[mechanic]


def test_unknown_variant_is_refused():
    with pytest.raises(ValueError):
        RuleSet(keys="sometimes")
    with pytest.raises(ValueError):
        RuleSet().with_variant("ice", "melt")


def test_with_variant_changes_one_field():
    base = RuleSet()
    changed = base.with_variant("blocks", "push_chain")
    assert changed.blocks == "push_chain"
    assert changed.keys == base.keys
    assert base.blocks == VARIANTS["blocks"][0]


def test_differing_requires_exactly_one_change():
    base = RuleSet()
    changed = base.with_variant("goals", "all")
    assert base.differing(changed) == "goals"
    assert base.differing(base.with_variant("keys", "keep")) == "keys"
    with pytest.raises(ValueError):
        base.differing(base)
    with pytest.raises(ValueError):
        base.differing(base.with_variant("goals", "all").with_variant("keys", "keep"))


def test_rule_pair_is_one_mechanic_and_both_orders_appear():
    seen = set()
    for seed in range(40):
        pair = rule_pair(random.Random(seed), RuleSet(goals="all"), "bridges")
        assert pair[0].differing(pair[1]) == "bridges"
        seen.add(pair[0].bridges)
    assert seen == set(VARIANTS["bridges"])


def test_random_rules_only_varies_present_mechanics():
    base = RuleSet()
    rules = random_rules(random.Random(3), {"keys"}, "keys")
    for mechanic in MECHANICS:
        if mechanic not in {"keys"}:
            assert rules.variant(mechanic) == base.variant(mechanic)
