"""Per-destination output presets. Internal tracking IDs never change."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


class Invalid(ValueError):
    def __init__(self, reason, *sources):
        super().__init__(reason, *sources)
        self.reason, self.sources = reason, sources


@dataclass(frozen=True)
class Rule:
    target: str = ""  # Empty means the original channel name.
    enabled: bool = True
    invert: bool = False
    bounds: tuple[float, float] | None = None

    def convert(self, value, native=(0., 1.), destination=None):
        low, high = native
        fraction = min(1., max(0., (value - low) / (high - low)))
        if self.invert:
            fraction = 1. - fraction
        a, b = self.bounds or destination or native
        return a + fraction * (b - a)


DEFAULT = Rule()


def valid_name(name):
    return isinstance(name, str) and 0 < len(name) <= 80 and name.isprintable() and name == name.strip()


def can_create_vts(name):
    return bool(re.fullmatch(r"[A-Za-z0-9]{4,32}", name))


def validate(rules, sources, *, direct, registered=None):
    """Check dormant channels too. Turning on OpenXR must never add a second writer."""
    if not isinstance(rules, dict) or rules.keys() - set(sources):
        raise Invalid("source")
    targets = {}
    for key in sources:
        rule = rules.get(key, DEFAULT)
        if not isinstance(rule, Rule) or type(rule.enabled) is not bool or type(rule.invert) is not bool:
            raise Invalid("format", key)
        name = rule.target
        if not isinstance(name, str) or (name and not valid_name(name)):
            raise Invalid("name", key)
        # VTS has built-in input IDs (e.g. HandLeftFinger_1_Thumb) that
        # cannot be created as new custom parameters. Recheck on connection.
        if (direct and name and not can_create_vts(name)
                and ((registered is not None and rule.enabled and name not in registered)
                     or not re.fullmatch(r"[A-Za-z0-9_]{4,80}", name))):
            raise Invalid("name", key)
        if rule.bounds is not None:
            low, high = (-1_000_000, 1_000_000) if direct else (0, 1)
            pair = rule.bounds
            if not (isinstance(pair, tuple) and len(pair) == 2
                    and all(type(v) in (int, float) for v in pair)
                    and low <= pair[0] < pair[1] <= high):
                raise Invalid("range", key)
        if rule.enabled:
            target = name or key
            if target in targets:
                raise Invalid("duplicate", targets[target], key)
            targets[target] = key


def encode(rules):
    return {source: asdict(rule) for source, rule in rules.items() if rule != DEFAULT}


def decode(data, sources, *, direct):
    if not isinstance(data, dict):
        raise Invalid("format")
    rules = {}
    for key, raw in data.items():
        if not isinstance(raw, dict) or raw.keys() != Rule.__dataclass_fields__.keys():
            raise Invalid("format")
        rule = Rule(**raw)
        if rule.bounds is not None:
            if not isinstance(rule.bounds, (list, tuple)):
                raise Invalid("format")
            rule = Rule(rule.target, rule.enabled, rule.invert, tuple(rule.bounds))
        rules[key] = rule
    validate(rules, sources, direct=direct)
    return rules


def presets(data, sources, *, direct):
    """Ignore damaged presets individually without disturbing other app settings."""
    result = {}
    raw = data.get("presets") if isinstance(data, dict) else None
    if isinstance(raw, dict):
        for name, entries in raw.items():
            if valid_name(name):
                try:
                    result[name] = decode(entries, sources, direct=direct)
                except Invalid:
                    continue
    active = data.get("active") if isinstance(data, dict) else None
    return (active if isinstance(active, str) and active in result else ""), result


def export_preset(path, kind, name, rules):
    # Never export addresses, API credentials, model files or the rest of settings.
    data = {"format": "gnm-outputs-v1", "kind": kind, "name": name, "rules": encode(rules)}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def import_preset(path, kind, sources):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise Invalid("format")
        return result

    with Path(path).open("rb") as stream:
        raw = stream.read(262145)
    if len(raw) > 262144:
        raise Invalid("format")
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)
    except (ValueError, RecursionError) as exc:
        raise Invalid("format") from exc
    if (not isinstance(data, dict) or set(data) != {"format", "kind", "name", "rules"}
            or data["format"] != "gnm-outputs-v1" or not valid_name(data["name"])):
        raise Invalid("format")
    if data["kind"] != kind:
        raise Invalid("kind")
    return data["name"], decode(data["rules"], sources, direct=kind == "direct")
