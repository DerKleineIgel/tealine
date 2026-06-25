"""Tests for the CLI module."""

import json
import tempfile
import pytest
from pathlib import Path
from io import StringIO

from tealine.cli import main, build_parser
from tealine.catalog import load_catalog


VALID_CATALOG = {
    "catalog": {"shop": "Test Shop", "location": "Somewhere", "schema_version": "0.1"},
    "teas": [
        {"id": "earl-grey", "name": "Earl Grey", "type": "black", "base": "black",
         "additives": ["bergamot"], "temperature_c": 95, "steep_seconds": 210,
         "mood_tags": ["classic", "reliable"], "time_of_day": ["morning", "afternoon"],
         "strength": "full", "caffeine": True, "notes": "Classic."},
        {"id": "chamomile", "name": "Chamomile", "type": "herbal", "base": "chamomile",
         "temperature_c": 95, "steep_seconds": 240,
         "mood_tags": ["rest", "soft"], "time_of_day": ["evening", "night"],
         "strength": "light", "caffeine": False, "notes": "For people who need to stop."}
    ],
    "mood_map": {"classic": ["earl-grey"], "rest": ["chamomile"]}
}


@pytest.fixture
def catalog_path(tmp_path):
    p = tmp_path / "catalog.json"
    p.write_text(json.dumps(VALID_CATALOG))
    return str(p)


class TestParser:
    def test_no_command_shows_help(self):
        parser = build_parser()
        # Should not crash
        args = parser.parse_args([])
        assert not hasattr(args, "func") or args.func is None or args.command is None

    def test_show_command(self):
        parser = build_parser()
        args = parser.parse_args(["show", "catalog.json"])
        assert args.command == "show"
        assert args.catalog == "catalog.json"

    def test_suggest_with_mood(self):
        parser = build_parser()
        args = parser.parse_args(["suggest", "catalog.json", "-m", "rest", "-t", "evening"])
        assert args.mood == "rest"
        assert args.time == "evening"

    def test_brew_command(self):
        parser = build_parser()
        args = parser.parse_args(["brew", "green", "--temp", "75", "--steep", "120"])
        assert args.tea_type == "green"
        assert args.temp == 75

    def test_brew_recommend_flag(self):
        parser = build_parser()
        args = parser.parse_args(["brew", "black", "--recommend"])
        assert args.recommend is True


class TestCommands:
    def test_show_returns_0(self, catalog_path):
        assert main(["show", catalog_path]) == 0

    def test_suggest_returns_0(self, catalog_path):
        assert main(["suggest", catalog_path, "-m", "rest", "-t", "evening"]) == 0

    def test_suggest_with_explain(self, catalog_path):
        assert main(["suggest", catalog_path, "-m", "classic", "--explain"]) == 0

    def test_moods_returns_0(self, catalog_path):
        assert main(["moods", catalog_path]) == 0

    def test_brew_returns_0(self):
        assert main(["brew", "green", "--temp", "75", "--steep", "120"]) == 0

    def test_brew_recommend_returns_0(self):
        assert main(["brew", "black", "--recommend"]) == 0

    def test_validate_valid(self, catalog_path, capsys):
        assert main(["validate", catalog_path]) == 0
        captured = capsys.readouterr()
        assert "Valid" in captured.out

    def test_validate_invalid(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"teas": []}))
        assert main(["validate", str(bad)]) == 1

    def test_info_returns_0(self, catalog_path):
        assert main(["info", catalog_path]) == 0

    def test_nonexistent_file_returns_1(self):
        assert main(["show", "/nonexistent.json"]) == 1
