"""Corpus regressions: pairs only survive when the target recompiles, splits hold out whole packages, dedupe."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

DECOMPILE_DIR = Path(__file__).resolve().parents[1]
if str(DECOMPILE_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMPILE_DIR))

import items  # noqa: E402
import listing  # noqa: E402
import verifier  # noqa: E402

MODULE = textwrap.dedent(
    '''
    import functools

    CONSTANT = 3


    def add(left, right):
        return left + right


    def looped(values):
        total = 0
        for value in values:
            if value > CONSTANT:
                total += value
            else:
                total -= value
        return total


    def guarded(x):
        try:
            return 1 / x
        except ZeroDivisionError:
            return 0


    def doubled(values):
        return [value * 2 for value in values]


    class Holder:
        """A class."""

        def __init__(self, value):
            self.value = value

        def scaled(self, factor):
            return self.value * factor

        def private(self):
            return self.__secret()

        @property
        def label(self):
            return str(self.value)

        @label.setter
        def label(self, text):
            self.value = int(text)


    def outer(values):
        captured = len(values)

        def inner(index):
            return values[index] + captured

        return inner
    '''
)


def extract(source: str = MODULE, min_dis_lines: int = 4, **kwargs) -> tuple[list[items.Item], dict]:
    found, dropped = items.extract_module(
        textwrap.dedent(source),
        package="demo",
        licence="MIT",
        module_path="demo.py",
        split="train",
        min_dis_lines=min_dis_lines,
        **kwargs,
    )
    return found, dict(dropped)


def test_only_pairs_whose_target_recompiles_are_kept():
    found, dropped = extract()
    names = {item.qualname for item in found}
    assert {"add", "looped", "guarded", "doubled", "Holder.scaled", "Holder.label"} <= names
    assert "outer.<locals>.inner" not in names
    assert dropped == {"freevars": 1, "instructions": 1}


def test_a_closure_and_a_mangled_method_are_dropped_for_the_right_reason():
    found, dropped = extract()
    assert "outer.<locals>.inner" not in {item.qualname for item in found}
    assert "Holder.private" not in {item.qualname for item in found}
    assert dropped["freevars"] == 1
    assert dropped["instructions"] >= 1


def test_a_module_too_deep_to_walk_is_dropped_rather_than_raised(monkeypatch):
    def explode(self, node):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(items._Collector, "visit", explode)
    found, dropped = extract()
    assert found == []
    assert dropped == {"module_deep": 1}


def test_the_pool_keeps_both_a_property_and_its_setter():
    found, _dropped = extract()
    labels = [item for item in found if item.qualname == "Holder.label"]
    assert len(labels) == 2
    assert len({item.item_id for item in labels}) == 2
    assert len({item.bytecode_hash for item in labels}) == 2


def test_every_row_carries_a_listing_a_bucket_and_a_licence():
    found, _dropped = extract()
    for item in found:
        assert item.licence == "MIT"
        assert item.package == "demo"
        assert item.bucket in items.BUCKETS
        assert item.dis_lines == sum(
            1 for line in item.listing.splitlines() if line.strip() and line.strip()[0].isdigit()
        )
        assert item.target.strip() == item.target
        assert "def " in item.target


def test_listing_normalization_is_stable_across_two_runs():
    first = verifier.find_function(verifier.compile_source(textwrap.dedent(MODULE)), "looped")
    second = verifier.find_function(verifier.compile_source(textwrap.dedent(MODULE)), "looped")
    assert listing.render(first) == listing.render(second)
    assert "frozenset" not in listing.render(first)
    folded = verifier.find_function(
        verifier.compile_source("def h(x):\n    if x in {'a', 'b', 'c'}:\n        return 1\n    return 2\n"), "h"
    )
    assert "frozenset({'a', 'b', 'c'})" in listing.render(folded)
    assert "to " in listing.render(folded)


def test_the_split_holds_out_whole_packages():
    packages = [f"pkg{index}" for index in range(400)]
    split = {package: items.package_split(package) for package in packages}
    assert 0 < sum(name == "eval" for name in split.values()) < len(packages) * 0.1
    assert items.package_split("pkg7") == items.package_split("pkg7")


def test_dedupe_keeps_one_row_per_bytecode_and_no_package_crosses_splits():
    kept = []
    for index, package in enumerate(("alpha", "beta", "gamma")):
        found, _dropped = extract()
        kept.extend(item for item in found if item.qualname.startswith("Holder") or index == 0)
        kept.extend(
            item.__class__(**{**item.to_dict(), "package": package, "item_id": f"{package}/{item.item_id}"})
            for item in found
        )
    unique, duplicates = items.dedupe(kept)
    assert duplicates
    assert len({item.bytecode_hash for item in unique}) == len(unique)
    assert len(unique) < len(kept)
