"""Tests for the catalog module."""

import json
import tempfile
import pytest
from pathlib import Path

from tealine.catalog import (
    TeaCatalog, Tea, load_catalog, validate, CatalogError,
)


VALID_CATALOG = {
    "catalog": {"shop": "Test Shop", "location": "Somewhere", "schema_version": "0.1"},
    "teas": [
        {
            "id": "earl-grey",
            "name": "Earl Grey",
            "type": "black",
            "base": "black",
            "additives": ["bergamot"],
            "temperature_c": 95,
            "steep_seconds": 210,
            "mood_tags": ["classic", "reliable"],
            "time_of_day": ["morning", "afternoon"],
            "strength": "full",
            "caffeine": True,
            "notes": "Classic."
        },
        {
            "id": "chamomile",
            "name": "Chamomile Nights",
            "type": "herbal",
            "base": "chamomile",
            "temperature_c": 95,
            "steep_seconds": 240,
            "mood_tags": ["rest", "soft"],
            "time_of_day": ["evening", "night"],
            "strength": "light",
            "caffeine": False,
            "notes": "For people who need to stop."
        }
    ],
    "mood_map": {
        "classic": ["earl-grey"],
        "rest": ["chamomile"]
    }
}


def _write_temp_catalog(data: dict) -> Path:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(data, f)
    f.close()
    return Path(f.name)


class TestValidation:
    def test_valid_catalog_passes(self):
        validate(VALID_CATALOG)

    def test_missing_catalog_key(self):
        data = {"teas": VALID_CATALOG["teas"]}
        with pytest.raises(CatalogError, match="catalog"):
            validate(data)

    def test_missing_teas(self):
        data = {"catalog": VALID_CATALOG["catalog"]}
        with pytest.raises(CatalogError, match="teas"):
            validate(data)

    def test_empty_teas_array(self):
        data = {**VALID_CATALOG, "teas": []}
        with pytest.raises(CatalogError, match="non-empty"):
            validate(data)

    def test_duplicate_tea_id(self):
        data = {**VALID_CATALOG, "teas": [VALID_CATALOG["teas"][0], VALID_CATALOG["teas"][0]]}
        with pytest.raises(CatalogError, match="Duplicate"):
            validate(data)

    def test_invalid_temperature(self):
        data = json.loads(json.dumps(VALID_CATALOG))
        data["teas"][0]["temperature_c"] = 150
        with pytest.raises(CatalogError, match="temperature"):
            validate(data)

    def test_invalid_time_of_day(self):
        data = json.loads(json.dumps(VALID_CATALOG))
        data["teas"][0]["time_of_day"] = ["lunchtime"]
        with pytest.raises(CatalogError, match="not valid"):
            validate(data)

    def test_invalid_strength(self):
        data = json.loads(json.dumps(VALID_CATALOG))
        data["teas"][0]["strength"] = "extreme"
        with pytest.raises(CatalogError, match="strength"):
            validate(data)

    def test_mood_map_references_unknown_tea(self):
        data = json.loads(json.dumps(VALID_CATALOG))
        data["mood_map"]["classic"] = ["nonexistent-tea"]
        with pytest.raises(CatalogError, match="unknown tea id"):
            validate(data)

    def test_missing_required_tea_key(self):
        data = json.loads(json.dumps(VALID_CATALOG))
        del data["teas"][0]["temperature_c"]
        with pytest.raises(CatalogError, match="temperature_c is required"):
            validate(data)


class TestLoading:
    def test_load_valid_catalog(self):
        path = _write_temp_catalog(VALID_CATALOG)
        catalog = load_catalog(path)
        assert catalog.shop == "Test Shop"
        assert catalog.schema_version == "0.1"
        assert len(catalog) == 2

    def test_load_nonexistent_file(self):
        with pytest.raises(CatalogError, match="not found"):
            load_catalog("/nonexistent/path.json")

    def test_load_invalid_json(self):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        f.write("{not valid json")
        f.close()
        with pytest.raises(CatalogError, match="Invalid JSON"):
            load_catalog(f.name)


class TestTeaCatalog:
    def test_by_id(self):
        path = _write_temp_catalog(VALID_CATALOG)
        catalog = load_catalog(path)
        tea = catalog.by_id("earl-grey")
        assert tea is not None
        assert tea.name == "Earl Grey"
        assert catalog.by_id("nonexistent") is None

    def test_by_mood_via_mood_map(self):
        path = _write_temp_catalog(VALID_CATALOG)
        catalog = load_catalog(path)
        teas = catalog.by_mood("classic")
        assert len(teas) == 1
        assert teas[0].id == "earl-grey"

    def test_by_mood_via_tag_fallback(self):
        path = _write_temp_catalog(VALID_CATALOG)
        catalog = load_catalog(path)
        teas = catalog.by_mood("soft")
        assert len(teas) == 1
        assert teas[0].id == "chamomile"

    def test_by_time(self):
        path = _write_temp_catalog(VALID_CATALOG)
        catalog = load_catalog(path)
        morning = catalog.by_time("morning")
        assert len(morning) == 1
        assert morning[0].id == "earl-grey"
        evening = catalog.by_time("evening")
        assert len(evening) == 1
        assert evening[0].id == "chamomile"

    def test_caffeine_filtering(self):
        path = _write_temp_catalog(VALID_CATALOG)
        catalog = load_catalog(path)
        assert len(catalog.caffeinated()) == 1
        assert len(catalog.decaf()) == 1

    def test_all_moods(self):
        path = _write_temp_catalog(VALID_CATALOG)
        catalog = load_catalog(path)
        moods = catalog.all_moods
        assert "classic" in moods
        assert "rest" in moods
        assert moods == sorted(moods)


class TestTeaDataclass:
    def test_brew_summary(self):
        tea = Tea.from_dict(VALID_CATALOG["teas"][0])
        assert "95°C" in tea.brew_summary()
        assert "3m 30s" in tea.brew_summary()
