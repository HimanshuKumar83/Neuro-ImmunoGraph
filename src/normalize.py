"""Deterministic alias normalization for neuroimmunology entities (Section 6.1).

Rules:
1. Canonicalize surface text by replacing Greek letters (alpha/beta/gamma/delta/kappa),
   lowercasing, stripping punctuation/hyphens, and collapsing whitespace.
2. Exact lookup against ``data/aliases.yaml`` (no fuzzy matching).
3. If ``type`` is provided, only entries matching that entity type are eligible.
4. Unmatched names return ``None`` (never silently dropped) so callers can count them.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_ALIASES_PATH = Path("data/aliases.yaml")

GREEK_MAP = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "κ": "kappa",
    "μ": "mu",
    "Α": "alpha",
    "Β": "beta",
    "Γ": "gamma",
    "Δ": "delta",
    "Κ": "kappa",
    "Μ": "mu",
}

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def canonicalize_surface(text: str) -> str:
    """Normalize surface string for exact alias lookup.

    Replaces Greek letters with spelled-out names, strips punctuation/hyphens,
    lowercases, and collapses whitespace.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    for greek, word in GREEK_MAP.items():
        s = s.replace(greek, f" {word} ")
    # Fold diacritics (e.g. ç -> c) after Greek-letter expansion
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("-", " ").replace("_", " ")
    s = _PUNCT_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip().lower()
    return s


@dataclass(frozen=True)
class EntityEntry:
    canonical_id: str
    entity_type: str
    preferred_name: str
    aliases: tuple[str, ...]


class AliasIndex:
    """In-memory exact-match alias dictionary loaded from ``aliases.yaml``."""

    def __init__(self, entries: dict[str, EntityEntry], status: str = "DRAFT") -> None:
        self.status = status
        self.entries = entries
        self._by_type: dict[str, dict[str, str]] = {}
        self._global: dict[str, str] = {}

        for cid, entry in entries.items():
            etype = entry.entity_type.lower()
            type_map = self._by_type.setdefault(etype, {})
            candidates = (cid, entry.preferred_name, *entry.aliases)
            for alias in candidates:
                key = canonicalize_surface(alias)
                if not key:
                    continue
                type_map.setdefault(key, cid)
                self._global.setdefault(key, cid)
                # Also index compact no-space form so "IL6" == "IL-6" == "IL 6"
                compact = key.replace(" ", "")
                if compact:
                    type_map.setdefault(compact, cid)
                    self._global.setdefault(compact, cid)

    def normalize(self, name: Optional[str], entity_type: Optional[str] = None) -> Optional[str]:
        """Map ``name`` to its ``canonical_id``, or ``None`` if unmatched."""
        if not name:
            return None
        key = canonicalize_surface(name)
        if not key:
            return None
        compact = key.replace(" ", "")

        if entity_type:
            tmap = self._by_type.get(entity_type.strip().lower(), {})
            return tmap.get(key) or tmap.get(compact)
        return self._global.get(key) or self._global.get(compact)


_DEFAULT_INDEX_CACHE: dict[Path, AliasIndex] = {}


def load_aliases(path: str | Path = DEFAULT_ALIASES_PATH) -> AliasIndex:
    """Load and index an ``aliases.yaml`` file."""
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    status = str(raw.get("status", "DRAFT"))
    raw_entities = raw.get("entities", {})
    entries: dict[str, EntityEntry] = {}
    for cid, spec in raw_entities.items():
        entries[cid] = EntityEntry(
            canonical_id=str(cid),
            entity_type=str(spec["type"]),
            preferred_name=str(spec.get("preferred_name", cid)),
            aliases=tuple(str(a) for a in spec.get("aliases", [])),
        )
    return AliasIndex(entries=entries, status=status)


def normalize(
    name: Optional[str],
    type: Optional[str] = None,  # noqa: A002 - matches spec signature normalize(name, type=None)
    aliases_path: str | Path = DEFAULT_ALIASES_PATH,
) -> Optional[str]:
    """Normalize an entity name to its ``canonical_id`` or ``None``."""
    p = Path(aliases_path).resolve()
    if p not in _DEFAULT_INDEX_CACHE:
        _DEFAULT_INDEX_CACHE[p] = load_aliases(p)
    return _DEFAULT_INDEX_CACHE[p].normalize(name, entity_type=type)


def clear_alias_cache() -> None:
    """Clear the cached alias index (useful in tests)."""
    _DEFAULT_INDEX_CACHE.clear()
