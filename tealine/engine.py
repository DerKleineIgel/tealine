"""Mood vectorization and scoring strategies for tea recommendations.

This is the heart of tealine. Instead of simple tag matching, we convert
each tea's mood tags into a high-dimensional vector and use cosine similarity
to find teas that match a described mood — even when the exact words differ.

The vector space is built from the union of all mood tags in the catalog.
Each tea is represented as a binary vector where 1 means the tea has that
mood tag. Queries (a user-described mood) are converted to vectors the same
way, and cosine similarity gives us a score in [0, 1].

This means "tired" and "rest" don't need to be the same word — if they
co-occur in the same teas, they naturally cluster in the vector space.

For the bias-correction problem (the Igel Blend overconfidence issue from
the Stachel & Tee dataset), we apply a damping factor based on how often
each tea has been recommended in past sessions. A tea recommended too
frequently gets damped down, giving under-represented teas a chance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from tealine.catalog import Tea, TeaCatalog


# ------------------------------------------------------------------ #
# Vector space                                                        #
# ------------------------------------------------------------------ #

@dataclass
class MoodVectorSpace:
    """A vector space built from the mood tags of a catalog.

    Dimensions are indexed by mood tag. Each tea gets a binary vector.
    Cosine similarity between a query vector and a tea vector tells us
    how well the tea matches the mood.
    """

    dimensions: list[str]
    _index: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_catalog(cls, catalog: TeaCatalog) -> "MoodVectorSpace":
        dims = sorted(catalog.all_moods)
        index = {mood: i for i, mood in enumerate(dims)}
        return cls(dimensions=dims, _index=index)

    def vectorize(self, moods: list[str]) -> list[float]:
        """Convert a list of mood tags to a binary vector."""
        vec = [0.0] * len(self.dimensions)
        for m in moods:
            key = m.lower().strip()
            if key in self._index:
                vec[self._index[key]] = 1.0
        return vec

    def vectorize_query(self, text: str) -> list[float]:
        """Convert a free-text query to a vector by matching against known moods."""
        words = [w.lower().strip(".,!?;:") for w in text.split()]
        vec = [0.0] * len(self.dimensions)
        for word in words:
            if word in self._index:
                vec[self._index[word]] = 1.0
            # Also check partial matches — "grounding" matches "ground"
            for dim in self.dimensions:
                if word in dim or dim in word:
                    vec[self._index[dim]] = 0.5  # partial match, half weight
        return vec

    @property
    def dim_count(self) -> int:
        return len(self.dimensions)


# ------------------------------------------------------------------ #
# Similarity functions                                                #
# ------------------------------------------------------------------ #

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors. Returns 0 if either is zero-length."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ------------------------------------------------------------------ #
# Scoring                                                             #
# ------------------------------------------------------------------ #

@dataclass
class ScoredTea:
    """A tea with a recommendation score and breakdown."""
    tea: Tea
    score: float
    mood_score: float
    time_score: float
    bias_penalty: float
    factors: dict[str, float] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"ScoredTea({self.tea.name!r}, score={self.score:.3f})"


def time_to_slot(hour: int) -> str:
    """Convert an hour (0-23) to a time-of-day slot."""
    if hour < 11:
        return "morning"
    elif hour < 14:
        return "afternoon"
    elif hour < 17:
        return "afternoon"
    else:
        return "evening"


def score_tea(
    tea: Tea,
    query_vec: list[float],
    tea_vec: list[float],
    time_of_day: str | None,
    bias_penalty: float = 0.0,
    mood_weight: float = 0.6,
    time_weight: float = 0.3,
    base_weight: float = 0.1,
) -> ScoredTea:
    """Score a single tea against a query.

    The final score is a weighted combination of:
      - mood_score: cosine similarity between query and tea mood vectors
      - time_score: 1.0 if the tea is available at the given time, 0.0 otherwise
      - base_score: a small baseline so every tea has non-zero score
      - bias_penalty: subtracted to counter over-recommendation

    Weights are configurable and sum to 1.0 by default.
    """
    mood_score = cosine_similarity(query_vec, tea_vec)

    if time_of_day:
        time_score = 1.0 if time_of_day.lower() in [t.lower() for t in tea.time_of_day] else 0.0
    else:
        time_score = 0.5  # neutral when no time specified

    base_score = 1.0  # every tea gets a small baseline

    raw = (mood_score * mood_weight +
           time_score * time_weight +
           base_score * base_weight)

    final = max(0.0, raw - bias_penalty)

    factors = {
        "mood_cosine": round(mood_score, 4),
        "time_match": round(time_score, 4),
        "bias_penalty": round(bias_penalty, 4),
    }

    return ScoredTea(
        tea=tea,
        score=round(final, 4),
        mood_score=round(mood_score, 4),
        time_score=round(time_score, 4),
        bias_penalty=round(bias_penalty, 4),
        factors=factors,
    )


# ------------------------------------------------------------------ #
# Recommendation engine                                               #
# ------------------------------------------------------------------ #

@dataclass
class BiasModel:
    """Tracks recommendation frequency and computes bias penalties.

    A tea that has been recommended N times out of T total recommendations
    has a frequency of N/T. If this exceeds the fair share (1/num_teas),
    a penalty is applied proportional to the excess.

    The penalty is capped at `max_penalty` to prevent completely hiding
    a popular tea — it should be damped, not buried.
    """
    counts: dict[str, int] = field(default_factory=dict)
    total: int = 0
    max_penalty: float = 0.15

    def record(self, tea_id: str) -> None:
        self.counts[tea_id] = self.counts.get(tea_id, 0) + 1
        self.total += 1

    def penalty(self, tea_id: str, num_teas: int) -> float:
        """Compute the bias penalty for a tea."""
        if self.total == 0 or num_teas == 0:
            return 0.0
        frequency = self.counts.get(tea_id, 0) / self.total
        fair_share = 1.0 / num_teas
        excess = max(0.0, frequency - fair_share)
        # Scale excess: if a tea is recommended at 2x its fair share, that's
        # a 100% excess, which maps to max_penalty * (excess / fair_share)
        if fair_share == 0:
            return 0.0
        ratio = excess / fair_share  # 0 = fair, 1 = double fair share
        return min(self.max_penalty, self.max_penalty * ratio)

    def stats(self) -> dict[str, float]:
        """Return frequency statistics per tea."""
        if self.total == 0:
            return {}
        return {tid: count / self.total for tid, count in sorted(self.counts.items())}


class RecommendationEngine:
    """The full recommendation engine.

    Combines mood vectorization, time-of-day filtering, and bias correction
    to produce ranked tea suggestions.

    Usage:
        catalog = load_catalog("tea-recommendation.json")
        engine = RecommendationEngine(catalog)
        results = engine.recommend(mood="grounding", time_of_day="morning")
    """

    def __init__(
        self,
        catalog: TeaCatalog,
        bias_model: BiasModel | None = None,
        mood_weight: float = 0.6,
        time_weight: float = 0.3,
        base_weight: float = 0.1,
    ):
        self.catalog = catalog
        self.vspace = MoodVectorSpace.from_catalog(catalog)
        self.bias_model = bias_model or BiasModel(max_penalty=0.15)
        self.mood_weight = mood_weight
        self.time_weight = time_weight
        self.base_weight = base_weight

        # Pre-compute tea vectors
        self._tea_vectors: dict[str, list[float]] = {
            tea.id: self.vspace.vectorize(tea.mood_tags)
            for tea in catalog.teas
        }

    def recommend(
        self,
        mood: str | None = None,
        time_of_day: str | None = None,
        hour: int | None = None,
        caffeine: bool | None = None,
        limit: int = 3,
        record: bool = True,
    ) -> list[ScoredTea]:
        """Return ranked tea recommendations.

        Args:
            mood: Free-text mood description. Matched against catalog mood tags.
            time_of_day: One of morning/afternoon/evening/night. Overrides hour.
            hour: 0-23. Used to derive time_of_day if not given.
            caffeine: True for caffeinated only, False for decaf only, None for all.
            limit: Maximum number of results.
            record: If True, records recommendations in the bias model.
        """
        # Resolve time of day
        if time_of_day is None and hour is not None:
            time_of_day = time_to_slot(hour)

        # Build query vector
        if mood:
            query_vec = self.vspace.vectorize_query(mood)
        else:
            # No mood specified — uniform vector (all teas score equally on mood)
            query_vec = [1.0] * self.vspace.dim_count

        # Filter candidates
        candidates = list(self.catalog.teas)
        if caffeine is True:
            candidates = [t for t in candidates if t.caffeine]
        elif caffeine is False:
            candidates = [t for t in candidates if not t.caffeine]

        # Score each candidate
        scored: list[ScoredTea] = []
        for tea in candidates:
            tea_vec = self._tea_vectors[tea.id]
            penalty = self.bias_model.penalty(tea.id, len(self.catalog.teas))
            result = score_tea(
                tea=tea,
                query_vec=query_vec,
                tea_vec=tea_vec,
                time_of_day=time_of_day,
                bias_penalty=penalty,
                mood_weight=self.mood_weight,
                time_weight=self.time_weight,
                base_weight=self.base_weight,
            )
            scored.append(result)

        # Sort by score descending
        scored.sort(key=lambda s: s.score, reverse=True)

        # Record in bias model
        if record:
            for s in scored[:limit]:
                self.bias_model.record(s.tea.id)

        return scored[:limit]

    def explain(self, result: ScoredTea) -> str:
        """Produce a human-readable explanation of a recommendation."""
        lines = [
            f"  Tea:      {result.tea.name}",
            f"  Score:    {result.score:.3f}",
            f"  Mood:     {result.mood_score:.3f} (cosine similarity)",
            f"  Time:     {result.time_score:.3f} (match for requested slot)",
            f"  Penalty:  -{result.bias_penalty:.3f} (bias correction)",
        ]
        if result.tea.notes:
            lines.append(f"  Notes:    {result.tea.notes}")
        lines.append(f"  Brew:     {result.tea.brew_summary()}")
        return "\n".join(lines)
