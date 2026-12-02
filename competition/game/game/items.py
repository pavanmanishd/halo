"""The stored form of one task item: map, rule pair, limit and certified label."""

from dataclasses import dataclass

from game.rules import RuleSet
from game.world import GameMap


@dataclass(frozen=True)
class Item:
    item_id: str
    split: str
    topology: str
    features: tuple[str, ...]
    changed: str
    limit: int
    witness: tuple[str, ...] | None
    winner: str | None
    optimal: int | None
    winnable_a: int | None
    winnable_b: int | None
    none_kind: str | None
    game_map: GameMap
    rules_a: RuleSet
    rules_b: RuleSet

    def answer(self) -> str:
        if self.witness is None:
            return "none"
        return f"{self.winner}: {' '.join(self.witness)}"

    def to_json(self) -> dict:
        return {
            "item_id": self.item_id,
            "split": self.split,
            "topology": self.topology,
            "features": list(self.features),
            "changed": self.changed,
            "limit": self.limit,
            "witness": list(self.witness) if self.witness is not None else None,
            "winner": self.winner,
            "optimal": self.optimal,
            "winnable_a": self.winnable_a,
            "winnable_b": self.winnable_b,
            "none_kind": self.none_kind,
            "map": self.game_map.to_json(),
            "rules_a": self.rules_a.as_dict(),
            "rules_b": self.rules_b.as_dict(),
        }

    @classmethod
    def from_json(cls, data: dict) -> "Item":
        witness = data["witness"]
        return cls(
            item_id=data["item_id"],
            split=data["split"],
            topology=data["topology"],
            features=tuple(data["features"]),
            changed=data["changed"],
            limit=int(data["limit"]),
            witness=tuple(witness) if witness is not None else None,
            winner=data["winner"],
            optimal=data["optimal"],
            winnable_a=data["winnable_a"],
            winnable_b=data["winnable_b"],
            none_kind=data["none_kind"],
            game_map=GameMap.from_json(data["map"]),
            rules_a=RuleSet(**data["rules_a"]),
            rules_b=RuleSet(**data["rules_b"]),
        )

    def rules_for(self, build: str) -> RuleSet:
        return self.rules_a if build == "A" else self.rules_b
