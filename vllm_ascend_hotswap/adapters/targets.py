"""Read-only target selection shared by live capture and shadow compilation."""

import sys
from dataclasses import dataclass
from typing import Callable

from ..core.types import ConsistencyError
from .quirks import first_input_norm


def resolve_symbol(symbol):
    parts = symbol.replace(":", ".").split(".")
    for i in range(len(parts) - 1, 0, -1):
        owner = sys.modules.get(".".join(parts[:i]))
        if owner is not None:
            for key in parts[i:-1]:
                owner = vars(owner)[key]
            return owner, parts[-1]
    raise ConsistencyError("unknown target", server_untouched=True)


def python_slots(targets, native_symbols=()):
    """Exclude native targets without renumbering later marker positions."""
    return {i: s for i, s in enumerate(targets) if s not in native_symbols}


@dataclass(frozen=True)
class TargetResolver:
    model: object
    draft: object = None
    resolve: Callable = resolve_symbol
    input_norm: Callable = first_input_norm

    def operator_groups(self, owner):
        groups = []
        for model in (self.model, self.draft):
            if model is None:
                continue
            named = getattr(model, "named_modules", None)
            rows = named() if callable(named) else (("", m) for m in model.modules())
            instances = [(p, m) for p, m in rows if isinstance(m, owner)]
            if instances:
                groups.append(instances)
        return groups

    def draft_slots(self, targets, native_symbols=()):
        if not targets or self.draft is None:
            return {}
        slots = {}
        for i, symbol in python_slots(targets, native_symbols).items():
            owner, key = self.resolve(symbol)
            if (
                isinstance(owner, type)
                and not isinstance(vars(owner)[key], (staticmethod, classmethod))
                and len(self.operator_groups(owner)) == 2
            ):
                slots[16 + i] = "draft:" + symbol
        return slots

    def representatives(self, groups, *, input_norm, fused):
        def representative(group):
            if input_norm:
                return self.input_norm(group, int(fused))[1]
            return next(
                (m for p, m in group if p == "model.norm" or p.endswith(".model.norm")),
                group[0][1],
            )

        selected = representative(groups[0]) if groups else None
        draft = representative(groups[1]) if len(groups) == 2 else None
        if draft is not None and draft is selected:
            raise ConsistencyError("ambiguous shared draft operator")

        return selected, draft
