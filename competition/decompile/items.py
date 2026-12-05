"""Turn a Python source tree into (bytecode listing → canonical source) pairs.

A pair is kept only when the canonical target — `ast.unparse` of the function with its decorators dropped —
compiles back to the original function's code object, so every training target is verified by construction.
"""

from __future__ import annotations

import ast
import copy
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import CodeType

import listing
import verifier

BUCKETS = ("<100", "100-400", ">400")
EVAL_FRACTION = 0.05


def bucket(dis_lines: int) -> str:
    if dis_lines > 400:
        return ">400"
    return "100-400" if dis_lines >= 100 else "<100"


@dataclass(frozen=True)
class Item:
    item_id: str
    package: str
    licence: str
    module_path: str
    qualname: str
    name: str
    listing: str
    target: str
    dis_lines: int
    source_lines: int
    bucket: str
    bytecode_hash: str
    split: str

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "package": self.package,
            "licence": self.licence,
            "module_path": self.module_path,
            "qualname": self.qualname,
            "name": self.name,
            "listing": self.listing,
            "target": self.target,
            "dis_lines": self.dis_lines,
            "source_lines": self.source_lines,
            "bucket": self.bucket,
            "bytecode_hash": self.bytecode_hash,
            "split": self.split,
        }

    @classmethod
    def from_dict(cls, row: dict) -> Item:
        return cls(**row)


class _Collector(ast.NodeVisitor):
    """Every function definition with the qualified name CPython gives its code object."""

    def __init__(self) -> None:
        self.scope: list[tuple[bool, str]] = []
        self.found: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = []

    def _qualname(self, name: str) -> str:
        parts: list[str] = []
        for is_function, scope_name in self.scope:
            parts.append(scope_name)
            if is_function:
                parts.append("<locals>")
        parts.append(name)
        return ".".join(parts)

    def _enter(self, node: ast.AST, name: str, is_function: bool) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            self.found.append((node, self._qualname(name)))
        self.scope.append((is_function, name))
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._enter(node, node.name, True)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._enter(node, node.name, True)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._enter(node, node.name, False)


def code_objects(module: CodeType) -> dict[str, list[CodeType]]:
    """Every code object in a module by qualified name, in definition order.

    A name can hold several code objects: a property and its setter, `@overload` stubs, a def under both
    branches of an `if`. The AST walk sees them in the same order, so each node takes the next one.
    """
    found: dict[str, list[CodeType]] = {}

    def walk(code: CodeType) -> None:
        for child in listing.nested(code):
            found.setdefault(child.co_qualname, []).append(child)
            walk(child)

    walk(module)
    return found


def canonical_source(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """The target: the function as top-level source, with decorators dropped so the code object stands alone."""
    plain = copy.deepcopy(node)
    plain.decorator_list = []
    return ast.unparse(plain)


def extract_module(
    source: str,
    *,
    package: str,
    licence: str,
    module_path: str,
    split: str,
    min_dis_lines: int = 12,
    max_dis_lines: int = 1500,
) -> tuple[list[Item], Counter]:
    dropped: Counter = Counter()
    try:
        module = verifier.compile_source(source, filename=module_path)
    except verifier.CompileError as error:
        dropped[f"module_{error.kind}"] += 1
        return [], dropped
    try:
        tree = ast.parse(source, filename=module_path)
    except (SyntaxError, ValueError):
        dropped["module_ast"] += 1
        return [], dropped

    collector = _Collector()
    try:
        collector.visit(tree)
    except RecursionError:
        dropped["module_deep"] += 1
        return [], dropped
    codes = code_objects(module)
    items: list[Item] = []
    taken: Counter = Counter()
    for node, qualname in collector.found:
        queue = codes.get(qualname) or []
        code = queue.pop(0) if queue else None
        if code is None:
            dropped["unmatched"] += 1
            continue
        dis_lines = listing.instruction_count(code)
        if dis_lines < min_dis_lines:
            dropped["short"] += 1
            continue
        if dis_lines > max_dis_lines:
            dropped["long"] += 1
            continue
        try:
            target = canonical_source(node)
        except (RecursionError, ValueError):
            dropped["unparse"] += 1
            continue
        result = verifier.verify(target, code, node.name)
        if not result.ok:
            dropped[result.kind] += 1
            continue
        taken[qualname] += 1
        suffix = "" if taken[qualname] == 1 else f"~{taken[qualname]}"
        items.append(
            Item(
                item_id=f"{package}/{module_path}:{qualname}{suffix}",
                package=package,
                licence=licence,
                module_path=module_path,
                qualname=qualname,
                name=node.name,
                listing=listing.render(code),
                target=target,
                dis_lines=dis_lines,
                source_lines=(node.end_lineno or node.lineno) - node.lineno + 1,
                bucket=bucket(dis_lines),
                bytecode_hash=verifier.bytecode_hash(code),
                split=split,
            )
        )
    return items, dropped


def extract_tree(
    root: Path,
    *,
    package: str,
    licence: str,
    split: str,
    min_dis_lines: int = 12,
    max_dis_lines: int = 1500,
) -> tuple[list[Item], Counter]:
    items: list[Item] = []
    dropped: Counter = Counter()
    paths = [root] if root.is_file() else sorted(root.rglob("*.py"))
    for path in paths:
        relative = path.name if root.is_file() else str(path.relative_to(root))
        if any(part.startswith(".") for part in Path(relative).parts):
            continue
        try:
            source = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            dropped["unreadable"] += 1
            continue
        found, module_dropped = extract_module(
            source,
            package=package,
            licence=licence,
            module_path=relative,
            split=split,
            min_dis_lines=min_dis_lines,
            max_dis_lines=max_dis_lines,
        )
        items.extend(found)
        dropped.update(module_dropped)
    return items, dropped


def package_split(package: str, eval_fraction: float = EVAL_FRACTION) -> str:
    """Hold out whole packages: a function never lands in eval because of its own content."""
    if not 0.0 < eval_fraction < 1.0:
        raise ValueError("eval_fraction must be in (0, 1)")
    digest = hashlib.sha256(package.encode()).digest()
    threshold = int(eval_fraction * 0xFFFFFFFF)
    return "eval" if int.from_bytes(digest[:4], "big") < threshold else "train"


def dedupe(items: list[Item]) -> tuple[list[Item], list[Item]]:
    """One row per distinct bytecode: sorted first, so the survivor does not depend on walk order."""
    seen: set[str] = set()
    kept: list[Item] = []
    dropped: list[Item] = []
    for item in sorted(items, key=lambda entry: (entry.split, entry.package, entry.module_path, entry.qualname)):
        if item.bytecode_hash in seen:
            dropped.append(item)
            continue
        seen.add(item.bytecode_hash)
        kept.append(item)
    return kept, dropped


def sample(entries: list[Item], count: int, *, stratify: bool = True) -> list[Item]:
    """A deterministic pick, spread over the length buckets so the long functions are always in the report."""
    ordered = sorted(entries, key=lambda entry: entry.bytecode_hash)
    if not stratify:
        return ordered[:count]
    buckets = {name: [entry for entry in ordered if entry.bucket == name] for name in BUCKETS}
    per_bucket = max(1, count // len(BUCKETS))
    chosen: list[Item] = []
    for name in BUCKETS:
        available = buckets[name]
        step = max(1, len(available) // per_bucket) if available else 1
        chosen.extend(available[::step][:per_bucket])
    return sorted(chosen, key=lambda entry: entry.bytecode_hash)[:count]


def summary(entries: list[Item]) -> dict:
    by_split: Counter = Counter(entry.split for entry in entries)
    by_bucket: Counter = Counter(entry.bucket for entry in entries)
    by_package: Counter = Counter(entry.package for entry in entries)
    lines = sorted(entry.dis_lines for entry in entries)
    return {
        "items": len(entries),
        "rows": dict(sorted(by_split.items())),
        "buckets": {name: by_bucket.get(name, 0) for name in BUCKETS},
        "packages": len(by_package),
        "dis_lines_median": lines[len(lines) // 2] if lines else 0,
        "dis_lines_p90": lines[int(len(lines) * 0.9)] if lines else 0,
        "dis_lines_max": lines[-1] if lines else 0,
    }
