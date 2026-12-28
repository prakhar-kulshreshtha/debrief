"""Estimated cost of a model call: its token usage times a price table.

The table is a JSON file a user can replace (see `load_prices`). A model the
table does not list has no cost at all, so a report shows "n/a" instead of a
number that was guessed.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .model import ApiCall

BUNDLED = Path(__file__).with_name("pricing.json")
RATES = ("input", "output", "cache_write_5m", "cache_write_1h", "cache_read")
# What may follow a listed id and still be the same model: a snapshot date and a context suffix.
_SAME_MODEL = re.compile(r"(-\d{8})?(\[[^\]]*\])?")


@dataclass
class PriceTable:
    as_of: str
    source: str
    models: List[Dict[str, Any]]
    modifiers: Dict[str, Any]
    path: str = ""


class PriceTableError(ValueError):
    """The price table that was asked for cannot be used. The message says which file and why."""


def _candidates(path: Optional[Path]) -> List[Path]:
    if path:
        return [Path(path)]
    named = os.environ.get("DEBRIEF_PRICING")
    if named:
        return [Path(named)]
    return [Path.home() / ".config" / "debrief" / "pricing.json", BUNDLED]


def load_prices(path: Optional[Path] = None) -> PriceTable:
    """The price table from `path`, else $DEBRIEF_PRICING, else the user's file, else the bundled one.

    A file that was asked for by name must exist and be valid. PriceTableError says which file and why.
    """
    candidates = _candidates(path)
    chosen = next((c for c in candidates if c.is_file()), candidates[0])
    try:
        raw = json.loads(chosen.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PriceTableError("price table %s: %s" % (chosen, e))
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        raise PriceTableError('price table %s: expected an object with a "models" list' % chosen)
    for entry in raw["models"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("match"), str) or not entry["match"]:
            raise PriceTableError('price table %s: every model needs a "match" id' % chosen)
        for rates in [entry] + list(entry.get("tiers") or []):
            missing = [r for r in RATES if not isinstance(rates.get(r), (int, float)) or isinstance(rates.get(r), bool)]
            if missing:
                raise PriceTableError("price table %s: %s is missing a number for %s"
                                 % (chosen, entry["match"], ", ".join(missing)))
    modifiers = raw.get("modifiers") if isinstance(raw.get("modifiers"), dict) else {}
    return PriceTable(as_of=str(raw.get("as_of") or ""), source=str(raw.get("source") or ""),
                      models=raw["models"], modifiers=modifiers, path=str(chosen))


def price_entry(model: str, table: PriceTable) -> Optional[Dict[str, Any]]:
    """The table entry for exactly this model, or None. Near misses are not priced."""
    for entry in table.models:
        match = entry["match"]
        if model.startswith(match) and _SAME_MODEL.fullmatch(model[len(match):]):
            return entry
    return None


def _factor(modifiers: Dict[str, Any], name: str, value: str) -> float:
    by_value = modifiers.get(name)
    found = by_value.get(value) if isinstance(by_value, dict) else None
    return float(found) if isinstance(found, (int, float)) else 1.0


def call_cost(call: ApiCall, table: PriceTable) -> Optional[float]:
    """US dollars for one call, or None when the table does not list its model."""
    entry = price_entry(call.model, table)
    if entry is None:
        return None
    usage = call.usage
    rates = {r: float(entry[r]) for r in RATES}
    prompt_tokens = usage.input + usage.cache_read + usage.cache_write_5m + usage.cache_write_1h
    for tier in sorted(entry.get("tiers") or [], key=lambda t: t.get("above_prompt_tokens", 0)):
        if prompt_tokens > tier.get("above_prompt_tokens", 0):
            rates = {r: float(tier[r]) for r in RATES}
    fast = entry.get("fast")
    if call.speed == "fast" and isinstance(fast, dict) and fast:
        # Fast mode names input and output prices. The cache prices keep their ratio to input.
        scale = float(fast["input"]) / rates["input"] if "input" in fast and rates["input"] else 1.0
        rates = {r: float(fast[r]) if r in fast else rates[r] * scale for r in RATES}
    cost = sum(getattr(usage, r) * rates[r] for r in RATES) / 1e6
    cost *= _factor(table.modifiers, "inference_geo", call.inference_geo)
    cost *= _factor(table.modifiers, "service_tier", call.service_tier)
    per_search = table.modifiers.get("web_search_per_request")
    if isinstance(per_search, (int, float)):
        cost += usage.web_search * float(per_search)
    return cost
