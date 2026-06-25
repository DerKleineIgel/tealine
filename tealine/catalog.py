"""Catalog loading and validation for tea-recommendation.json files.

This module provides the TeaCatalog class and a standalone validator.
It is deliberately dependency-free: no jsonschema, no pydantic, no
external libraries. The schema is small enough to validate by hand,
and validating by hand means the validator is self-documenting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------ #
# Schema constants — the shape of a valid tea-recommendation.json     #
# ------------------------------------------------------------------ #

REQUIRED_CATALOG_KEYS: frozenset[str] = frozenset({"shop", "schema_version"})
REQUIRED_TEA_KEYS: frozenset[str] = frozenset({
    "id", "name", "type", "base", "temperature_c", "steep_seconds",
    "mood_tags", "time_of_day", "strength", "caffeine",
})
VALID_STRENGTHS: frozenset[str] = frozenset({"light", "medium-light", "medium", "full"})
VALID_TIMES: frozenset[str] = frozenset({"morning", "afternoon", "evening", "night"})


class CatalogError(Exception):
    """Raised when a catalog file is invalid or cannot be loaded."""


@dataclass
class Tea:
    """A single tea entry in the catalog."""

    id: str
    name: str
    type: str
    base: str
    temperature_c: float
    steep_seconds: float
    mood_tags: list[str]
    time_of_day: list[str]
    strength: str
    caffeine: bool
    additives: list[str] = field(default_factory=list)
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Tea":
        return cls(
            id=data["id"],
            name=data["name"],
            type=data["type"],
            base=data.get("base", data["type"]),
            temperature_c=float(data["temperature_c"]),
            steep_seconds=float(data["steep_seconds"]),
            mood_tags=list(data["mood_tags"]),
            time_of_day=list(data["time_of_day"]),
            strength=data.get("strength", "medium"),
            caffeine=bool(data.get("caffeine", False)),
            additives=list(data.get("additives", [])),
            notes=data.get("notes", ""),
        )

    def brew_summary(self) -> str:
        """One-line brewing instructions."""
        mins, secs = divmod(int(self.steep_seconds), 60)
        time_str = f"{mins}m {secs}s" if secs else f"{mins}m"
        return f"{int(self.temperature_c)}°C for {time_str}"


@dataclass
class TeaCatalog:
    """A loaded and validated tea-recommendation.json catalog."""

    shop: str
    schema_version: str
    teas: list[Tea]
    mood_map: dict[str, list[str]]
    raw: dict[str, Any]

    def __len__(self) -> int:
        return len(self.teas)

    def __repr__(self) -> str:
        return (
            f"TeaCatalog(shop={self.shop!r}, version={self.schema_version!r}, "
            f"teas={len(self.teas)}, moods={len(self.mood_map)})"
        )

    def by_id(self, tea_id: str) -> Tea | None:
        for tea in self.teas:
            if tea.id == tea_id:
                return tea
        return None

    def by_mood(self, mood: str) -> list[Tea]:
        """Return teas matching a mood tag, checking mood_map first, then tags."""
        mood_lower = mood.lower().strip()
        # Try the explicit mood_map
        if mood_lower in self.mood_map:
            ids = set(self.mood_map[mood_lower])
            return [t for t in self.teas if t.id in ids]
        # Fall back to scanning mood_tags directly
        return [t for t in self.teas if mood_lower in [m.lower() for m in t.mood_tags]]

    def by_time(self, time_of_day: str) -> list[Tea]:
        t = time_of_day.lower().strip()
        return [tea for tea in self.teas if t in [s.lower() for s in tea.time_of_day]]

    def caffeinated(self) -> list[Tea]:
        return [t for t in self.teas if t.caffeine]

    def decaf(self) -> list[Tea]:
        return [t for t in self.teas if not t.caffeine]

    @property
    def all_moods(self) -> list[str]:
        seen: set[str] = set()
        for tea in self.teas:
            seen.update(tea.mood_tags)
        return sorted(seen)

    @property
    def all_times(self) -> list[str]:
        seen: set[str] = set()
        for tea in self.teas:
            seen.update(tea.time_of_day)
        return sorted(seen)


# ------------------------------------------------------------------ #
# Loading                                                             #
# ------------------------------------------------------------------ #

def load_catalog(path: str | Path) -> TeaCatalog:
    """Load and validate a tea-recommendation.json file. Raises CatalogError on failure."""
    path = Path(path)
    if not path.exists():
        raise CatalogError(f"File not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise CatalogError(f"Invalid JSON in {path}: {e}") from e

    validate(data)
    return _build_catalog(data)


def validate(data: dict[str, Any]) -> None:
    """Validate a parsed catalog dict. Raises CatalogError with all errors found."""
    errors: list[str] = []

    # --- catalog section ---
    catalog = data.get("catalog")
    if not isinstance(catalog, dict):
        errors.append("Missing 'catalog' object")
    else:
        for key in REQUIRED_CATALOG_KEYS:
            if key not in catalog:
                errors.append(f"catalog.{key} is required")

    # --- teas section ---
    teas = data.get("teas")
    if not isinstance(teas, list) or len(teas) == 0:
        errors.append("'teas' must be a non-empty array")
    else:
        seen_ids: set[str] = set()
        for i, tea in enumerate(teas):
            prefix = f"teas[{i}]"
            if not isinstance(tea, dict):
                errors.append(f"{prefix} must be an object")
                continue

            for key in REQUIRED_TEA_KEYS:
                if key not in tea:
                    errors.append(f"{prefix}.{key} is required")

            tea_id = tea.get("id", "")
            if not isinstance(tea_id, str) or not tea_id:
                errors.append(f"{prefix}.id must be a non-empty string")
            elif tea_id in seen_ids:
                errors.append(f"Duplicate tea id: '{tea_id}'")
            else:
                seen_ids.add(tea_id)

            if isinstance(tea.get("temperature_c"), (int, float)):
                if not (0 < tea["temperature_c"] <= 100):
                    errors.append(f"{prefix}.temperature_c must be between 0 and 100")
            else:
                errors.append(f"{prefix}.temperature_c must be a number")

            if isinstance(tea.get("steep_seconds"), (int, float)):
                if tea["steep_seconds"] <= 0:
                    errors.append(f"{prefix}.steep_seconds must be positive")
            else:
                errors.append(f"{prefix}.steep_seconds must be a number")

            if not isinstance(tea.get("mood_tags"), list) or not tea["mood_tags"]:
                errors.append(f"{prefix}.mood_tags must be a non-empty array")

            if not isinstance(tea.get("time_of_day"), list) or not tea["time_of_day"]:
                errors.append(f"{prefix}.time_of_day must be a non-empty array")
            else:
                for t in tea["time_of_day"]:
                    if t.lower() not in VALID_TIMES:
                        errors.append(f"{prefix}.time_of_day: '{t}' is not valid "
                                      f"(must be one of {sorted(VALID_TIMES)})")

            strength = tea.get("strength", "")
            if strength and strength not in VALID_STRENGTHS:
                errors.append(f"{prefix}.strength '{strength}' is not valid "
                              f"(must be one of {sorted(VALID_STRENGTHS)})")

    # --- mood_map (optional but validated if present) ---
    mood_map = data.get("mood_map")
    if mood_map is not None:
        if not isinstance(mood_map, dict):
            errors.append("'mood_map' must be an object")
        else:
            tea_ids = seen_ids if not errors else set()
            for mood, ids in mood_map.items():
                if not isinstance(ids, list):
                    errors.append(f"mood_map.{mood} must be an array of tea ids")
                elif tea_ids:
                    for tid in ids:
                        if tid not in tea_ids:
                            errors.append(f"mood_map.{mood} references unknown tea id: '{tid}'")

    if errors:
        raise CatalogError("Validation failed:\n  " + "\n  ".join(errors))


def _build_catalog(data: dict[str, Any]) -> TeaCatalog:
    """Build a TeaCatalog from validated data."""
    catalog_meta = data.get("catalog", {})
    teas = [Tea.from_dict(t) for t in data.get("teas", [])]
    mood_map = data.get("mood_map", {})
    return TeaCatalog(
        shop=catalog_meta.get("shop", "Unknown"),
        schema_version=catalog_meta.get("schema_version", "?"),
        teas=teas,
        mood_map=mood_map,
        raw=data,
    )
