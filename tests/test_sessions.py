"""Tests for the session analysis module."""

import json
import tempfile
import pytest
from pathlib import Path

from tealine.sessions import (
    SessionRecord, load_sessions, analyze_sessions,
    wilson_score_interval, TeaStats, SessionReport,
)


def _make_sessions(n: int = 10) -> list[SessionRecord]:
    """Generate n synthetic session records."""
    records = []
    for i in range(n):
        tea = "igel-blend" if i % 3 != 0 else "earl-grey"
        accepted = (i % 5 != 0)  # 80% acceptance
        records.append(SessionRecord(
            session_id=f"s{i:03d}",
            timestamp=f"2026-06-{15 + i // 10:02d}T10:00:00",
            mood_input=["grounding", "focus", "rest"][i % 3],
            suggested_tea=tea,
            accepted=accepted,
            time_of_day=["morning", "afternoon", "evening"][i % 3],
        ))
    return records


def _write_sessions_json(records: list[dict]) -> Path:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(records, f)
    f.close()
    return Path(f.name)


class TestWilsonInterval:
    def test_all_successes(self):
        lower, upper = wilson_score_interval(10, 10)
        assert lower > 0.5
        assert upper <= 1.0

    def test_no_successes(self):
        lower, upper = wilson_score_interval(0, 10)
        assert lower == 0.0
        assert upper < 0.5

    def test_half_success(self):
        lower, upper = wilson_score_interval(5, 10)
        assert 0.2 < lower < 0.5
        assert 0.5 < upper < 0.8

    def test_zero_total(self):
        lower, upper = wilson_score_interval(0, 0)
        assert (lower, upper) == (0.0, 0.0)

    def test_small_sample_wider_interval(self):
        """Small samples should have wider intervals than large ones."""
        lower_small, upper_small = wilson_score_interval(8, 10)
        lower_large, upper_large = wilson_score_interval(800, 1000)
        assert (upper_small - lower_small) > (upper_large - lower_large)


class TestLoadSessions:
    def test_load_array_format(self):
        data = [
            {"session_id": "s1", "timestamp": "2026-06-15T10:00", "mood": "focus",
             "suggested_tea": "sencha", "accepted": True, "time_of_day": "morning"},
        ]
        path = _write_sessions_json(data)
        records = load_sessions(path)
        assert len(records) == 1
        assert records[0].suggested_tea == "sencha"
        assert records[0].accepted is True

    def test_load_wrapped_format(self):
        data = {"sessions": [
            {"session_id": "s1", "timestamp": "2026-06-15T10:00", "mood_input": "rest",
             "suggested_tea": "chamomile", "accepted": False, "time_of_day": "evening"},
        ]}
        path = _write_sessions_json(data)
        records = load_sessions(path)
        assert len(records) == 1
        assert records[0].accepted is False


class TestAnalyzeSessions:
    def test_basic_counts(self):
        sessions = _make_sessions(10)
        report = analyze_sessions(sessions)
        assert report.total_sessions == 10
        assert report.total_accepted == 8
        assert report.total_rejected == 2

    def test_overall_acceptance(self):
        sessions = _make_sessions(10)
        report = analyze_sessions(sessions)
        assert report.overall_acceptance == pytest.approx(0.8)

    def test_per_tea_stats(self):
        sessions = _make_sessions(10)
        report = analyze_sessions(sessions)
        assert "igel-blend" in report.per_tea
        assert "earl-grey" in report.per_tea
        igel = report.per_tea["igel-blend"]
        assert igel.suggestions > 0
        assert igel.accepted + igel.rejected == igel.suggestions

    def test_wilson_ci_on_overall(self):
        sessions = _make_sessions(10)
        report = analyze_sessions(sessions)
        assert 0.0 < report.wilson_lower < report.overall_acceptance
        assert report.wilson_upper > report.overall_acceptance

    def test_per_time_slot(self):
        sessions = _make_sessions(10)
        report = analyze_sessions(sessions)
        assert "morning" in report.per_time
        assert "afternoon" in report.per_time
        assert "evening" in report.per_time

    def test_mood_distribution(self):
        sessions = _make_sessions(10)
        report = analyze_sessions(sessions)
        assert "grounding" in report.mood_distribution
        assert "focus" in report.mood_distribution
        assert "rest" in report.mood_distribution

    def test_extremes(self):
        sessions = _make_sessions(30)
        report = analyze_sessions(sessions)
        assert report.most_recommended != ""
        assert report.most_accepted != ""

    def test_summary_is_string(self):
        sessions = _make_sessions(10)
        report = analyze_sessions(sessions)
        s = report.summary()
        assert isinstance(s, str)
        assert "Total sessions" in s
        assert "Per-tea" in s

    def test_empty_sessions(self):
        report = analyze_sessions([])
        assert report.total_sessions == 0
        assert report.overall_acceptance == 0.0
