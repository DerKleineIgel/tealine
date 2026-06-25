"""Session data analysis for tea recommendation engines.

Analyses the JSON session log that the Tea Profile Mapper produces.
Computes acceptance rates, time-of-day patterns, per-tea statistics,
and confidence intervals using the Wilson score method.

This is the analytical layer that turned 124 cups of raw data into
the blog post "What 124 Cups Taught Me About Rhythm."
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SessionRecord:
    """A single recommendation session."""
    session_id: str
    timestamp: str
    mood_input: str
    suggested_tea: str
    accepted: bool
    time_of_day: str = ""
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionRecord":
        return cls(
            session_id=data.get("session_id", ""),
            timestamp=data.get("timestamp", ""),
            mood_input=data.get("mood_input", data.get("mood", "")),
            suggested_tea=data.get("suggested_tea", data.get("suggestion", "")),
            accepted=bool(data.get("accepted", False)),
            time_of_day=data.get("time_of_day", ""),
            notes=data.get("notes", ""),
        )


@dataclass
class TeaStats:
    """Statistics for a single tea across all sessions."""
    tea_id: str
    suggestions: int = 0
    accepted: int = 0
    rejected: int = 0
    acceptance_rate: float = 0.0
    wilson_lower: float = 0.0
    wilson_upper: float = 0.0

    @property
    def rejection_rate(self) -> float:
        return 1.0 - self.acceptance_rate


@dataclass
class TimeSlotStats:
    """Statistics for a time-of-day slot."""
    slot: str
    suggestions: int = 0
    accepted: int = 0
    acceptance_rate: float = 0.0


@dataclass
class SessionReport:
    """Full analysis report of a session dataset."""
    total_sessions: int
    total_accepted: int
    total_rejected: int
    overall_acceptance: float
    per_tea: dict[str, TeaStats]
    per_time: dict[str, TimeSlotStats]
    mood_distribution: dict[str, int]
    most_recommended: str
    most_accepted: str
    most_rejected: str
    wilson_lower: float
    wilson_upper: float

    def summary(self) -> str:
        """Human-readable summary of the report."""
        lines = [
            f"Total sessions:     {self.total_sessions}",
            f"Accepted:           {self.total_accepted} ({self.overall_acceptance*100:.1f}%)",
            f"Rejected:           {self.total_rejected}",
            f"Wilson 95% CI:      [{self.wilson_lower:.3f}, {self.wilson_upper:.3f}]",
            "",
            "Per-tea breakdown:",
        ]
        for tea_id, stats in sorted(self.per_tea.items(), key=lambda x: -x[1].suggestions):
            lines.append(
                f"  {tea_id:20s}  {stats.suggestions:3d} suggested, "
                f"{stats.accepted:3d} accepted ({stats.acceptance_rate*100:5.1f}%)  "
                f"CI [{stats.wilson_lower:.3f}, {stats.wilson_upper:.3f}]"
            )

        lines.append("")
        lines.append("Per-time-slot breakdown:")
        for slot, stats in sorted(self.per_time.items()):
            lines.append(
                f"  {slot:12s}  {stats.suggestions:3d} suggested, "
                f"{stats.accepted:3d} accepted ({stats.acceptance_rate*100:5.1f}%)"
            )

        if self.mood_distribution:
            lines.append("")
            lines.append("Top moods:")
            for mood, count in sorted(self.mood_distribution.items(), key=lambda x: -x[1])[:5]:
                lines.append(f"  {mood:20s}  {count}")

        return "\n".join(lines)


# ------------------------------------------------------------------ #
# Statistical functions                                               #
# ------------------------------------------------------------------ #

def wilson_score_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion.

    Better than the normal approximation when sample sizes are small
    or when the proportion is near 0 or 1.

    Returns (lower, upper) bounds.
    """
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    n = total
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    spread = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denominator
    return (max(0.0, centre - spread), min(1.0, centre + spread))


# ------------------------------------------------------------------ #
# Analysis                                                            #
# ------------------------------------------------------------------ #

def load_sessions(path: str | Path) -> list[SessionRecord]:
    """Load session records from a JSON file (array of session objects)."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "sessions" in data:
        data = data["sessions"]
    return [SessionRecord.from_dict(r) for r in data]


def analyze_sessions(sessions: list[SessionRecord]) -> SessionReport:
    """Produce a full analysis report from session records.

    Computes:
      - Overall acceptance rate with Wilson CI
      - Per-tea acceptance rates with Wilson CIs
      - Per-time-slot acceptance rates
      - Mood input distribution
      - Most/least recommended teas
    """
    total = len(sessions)
    accepted = sum(1 for s in sessions if s.accepted)
    rejected = total - accepted
    overall = accepted / total if total else 0.0
    ci_lower, ci_upper = wilson_score_interval(accepted, total)

    # Per-tea
    tea_data: dict[str, dict[str, int]] = {}
    for s in sessions:
        if s.suggested_tea not in tea_data:
            tea_data[s.suggested_tea] = {"suggested": 0, "accepted": 0}
        tea_data[s.suggested_tea]["suggested"] += 1
        if s.accepted:
            tea_data[s.suggested_tea]["accepted"] += 1

    per_tea: dict[str, TeaStats] = {}
    for tea_id, counts in tea_data.items():
        n = counts["suggested"]
        a = counts["accepted"]
        wl, wu = wilson_score_interval(a, n)
        per_tea[tea_id] = TeaStats(
            tea_id=tea_id,
            suggestions=n,
            accepted=a,
            rejected=n - a,
            acceptance_rate=a / n if n else 0.0,
            wilson_lower=wl,
            wilson_upper=wu,
        )

    # Per-time-slot
    slot_data: dict[str, dict[str, int]] = {}
    for s in sessions:
        slot = s.time_of_day or "unknown"
        if slot not in slot_data:
            slot_data[slot] = {"suggested": 0, "accepted": 0}
        slot_data[slot]["suggested"] += 1
        if s.accepted:
            slot_data[slot]["accepted"] += 1

    per_time: dict[str, TimeSlotStats] = {}
    for slot, counts in slot_data.items():
        n = counts["suggested"]
        a = counts["accepted"]
        per_time[slot] = TimeSlotStats(
            slot=slot,
            suggestions=n,
            accepted=a,
            acceptance_rate=a / n if n else 0.0,
        )

    # Mood distribution
    mood_dist: dict[str, int] = {}
    for s in sessions:
        mood = s.mood_input.lower().strip()
        if mood:
            mood_dist[mood] = mood_dist.get(mood, 0) + 1

    # Extremes
    most_rec = max(per_tea, key=lambda t: per_tea[t].suggestions) if per_tea else ""
    most_acc = max(per_tea, key=lambda t: per_tea[t].accepted) if per_tea else ""
    most_rej = max(per_tea, key=lambda t: per_tea[t].rejected) if per_tea else ""

    return SessionReport(
        total_sessions=total,
        total_accepted=accepted,
        total_rejected=rejected,
        overall_acceptance=overall,
        per_tea=per_tea,
        per_time=per_time,
        mood_distribution=mood_dist,
        most_recommended=most_rec,
        most_accepted=most_acc,
        most_rejected=most_rej,
        wilson_lower=ci_lower,
        wilson_upper=ci_upper,
    )
