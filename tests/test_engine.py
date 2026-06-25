"""Tests for the recommendation engine."""

import pytest
from tealine.catalog import TeaCatalog, Tea
from tealine.engine import (
    MoodVectorSpace, RecommendationEngine, BiasModel,
    cosine_similarity, time_to_slot, score_tea, ScoredTea,
)


# ---- Fixtures ----

def _make_catalog() -> TeaCatalog:
    teas = [
        Tea("igel-blend", "Igel Blend", "rooibos", "rooibos", 98, 300,
            ["grounding", "brave", "earthy", "small"], ["morning", "afternoon", "evening"],
            "medium", False, ["ginger"], "Warm all the way down."),
        Tea("sencha-no-7", "Sencha No. 7", "green", "sencha", 75, 120,
            ["focus", "serious", "clear", "steady"], ["morning", "afternoon"],
            "medium-light", True, [], "The serious green."),
        Tea("chamomile-nights", "Chamomile Nights", "herbal", "chamomile", 95, 240,
            ["rest", "stop", "release", "soft"], ["evening", "night"],
            "light", False, [], "For people who need to stop."),
        Tea("oolong-of-thinking", "Oolong of Thinking", "oolong", "oolong", 88, 180,
            ["ponder", "curious", "unhurried", "start"], ["afternoon"],
            "medium", True, [], "For people who need to start."),
        Tea("earl-grey", "Earl Grey", "black", "black", 95, 210,
            ["classic", "correct", "non-negotiable", "reliable"], ["morning", "afternoon"],
            "full", True, ["bergamot"], "Classic. Correct."),
    ]
    mood_map = {
        "grounding": ["igel-blend"], "brave": ["igel-blend"],
        "focus": ["sencha-no-7", "oolong-of-thinking"],
        "rest": ["chamomile-nights"], "stop": ["chamomile-nights"],
        "ponder": ["oolong-of-thinking"], "classic": ["earl-grey"],
    }
    return TeaCatalog("Test Shop", "0.1", teas, mood_map, {})


@pytest.fixture
def catalog():
    return _make_catalog()


@pytest.fixture
def engine(catalog):
    return RecommendationEngine(catalog)


# ---- Cosine similarity ----

class TestCosineSimilarity:
    def test_identical_vectors(self):
        assert cosine_similarity([1, 0, 1], [1, 0, 1]) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)

    def test_zero_vector(self):
        assert cosine_similarity([0, 0], [1, 1]) == 0.0

    def test_partial_similarity(self):
        # [1,1,0] vs [1,0,0] — 45 degrees
        result = cosine_similarity([1, 1, 0], [1, 0, 0])
        assert 0.5 < result < 1.0


# ---- Mood vector space ----

class TestMoodVectorSpace:
    def test_from_catalog(self, catalog):
        vspace = MoodVectorSpace.from_catalog(catalog)
        assert vspace.dim_count == len(catalog.all_moods)

    def test_vectorize_known_mood(self, catalog):
        vspace = MoodVectorSpace.from_catalog(catalog)
        vec = vspace.vectorize(["grounding"])
        assert sum(vec) == 1.0  # one dimension active

    def test_vectorize_unknown_mood(self, catalog):
        vspace = MoodVectorSpace.from_catalog(catalog)
        vec = vspace.vectorize(["nonexistent"])
        assert sum(vec) == 0.0

    def test_vectorize_query_partial_match(self, catalog):
        vspace = MoodVectorSpace.from_catalog(catalog)
        # "ground" should partially match "grounding"
        vec = vspace.vectorize_query("ground")
        assert any(v > 0 for v in vec)


# ---- Time slot ----

class TestTimeSlot:
    def test_morning(self):
        assert time_to_slot(8) == "morning"
        assert time_to_slot(10) == "morning"

    def test_afternoon(self):
        assert time_to_slot(12) == "afternoon"
        assert time_to_slot(15) == "afternoon"

    def test_evening(self):
        assert time_to_slot(18) == "evening"
        assert time_to_slot(22) == "evening"


# ---- Bias model ----

class TestBiasModel:
    def test_no_data_no_penalty(self):
        model = BiasModel()
        assert model.penalty("any-tea", 5) == 0.0

    def test_fair_distribution_no_penalty(self):
        model = BiasModel()
        # Recommend each tea once out of 5 total, with 5 teas — fair
        for tid in ["a", "b", "c", "d", "e"]:
            model.record(tid)
        for tid in ["a", "b", "c", "d", "e"]:
            assert model.penalty(tid, 5) == 0.0

    def test_overrepresented_tea_gets_penalty(self):
        model = BiasModel()
        # Recommend tea "a" 4 times out of 5 total
        for _ in range(4):
            model.record("a")
        model.record("b")
        penalty_a = model.penalty("a", 5)
        penalty_b = model.penalty("b", 5)
        assert penalty_a > 0
        assert penalty_b == 0.0  # underrepresented, no penalty

    def test_penalty_capped(self):
        model = BiasModel(max_penalty=0.15)
        # Recommend tea "a" 100 times
        for _ in range(100):
            model.record("a")
        assert model.penalty("a", 2) <= 0.15

    def test_stats(self):
        model = BiasModel()
        model.record("a")
        model.record("a")
        model.record("b")
        stats = model.stats()
        assert stats["a"] == pytest.approx(2/3)
        assert stats["b"] == pytest.approx(1/3)


# ---- Recommendation engine ----

class TestRecommendationEngine:
    def test_basic_recommendation(self, engine):
        results = engine.recommend(mood="grounding", time_of_day="morning")
        assert len(results) > 0
        assert results[0].tea.id == "igel-blend"

    def test_mood_match_ranks_higher(self, engine):
        results = engine.recommend(mood="focus", time_of_day="morning")
        # Sencha should rank high for "focus"
        top_ids = [r.tea.id for r in results]
        assert "sencha-no-7" in top_ids

    def test_time_filtering(self, engine):
        results = engine.recommend(mood="rest", time_of_day="morning")
        # Chamomile is evening/night only — should still appear but with lower time score
        for r in results:
            if r.tea.id == "chamomile-nights":
                assert r.time_score == 0.0

    def test_caffeine_filter(self, engine):
        results = engine.recommend(mood="focus", caffeine=True)
        for r in results:
            assert r.tea.caffeine is True

    def test_decaf_filter(self, engine):
        results = engine.recommend(mood="rest", caffeine=False)
        for r in results:
            assert r.tea.caffeine is False

    def test_limit(self, engine):
        results = engine.recommend(mood="focus", limit=2)
        assert len(results) <= 2

    def test_bias_correction_lowers_overrecommended(self, engine):
        # Recommend many times to build up bias
        for _ in range(20):
            engine.recommend(mood="grounding", record=True)

        # Igel Blend should now have a bias penalty
        results = engine.recommend(mood="grounding", record=False)
        igel_result = next(r for r in results if r.tea.id == "igel-blend")
        assert igel_result.bias_penalty > 0

    def test_explain_returns_string(self, engine):
        results = engine.recommend(mood="focus")
        explanation = engine.explain(results[0])
        assert isinstance(explanation, str)
        assert results[0].tea.name in explanation

    def test_scores_are_sorted(self, engine):
        results = engine.recommend(mood="focus", limit=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_hour_derives_time(self, engine):
        results_morning = engine.recommend(mood="focus", hour=9)
        results_evening = engine.recommend(mood="focus", hour=20)
        # Morning should favour caffeinated teas more (time_score=1 for morning teas)
        morning_names = [r.tea.name for r in results_morning]
        evening_names = [r.tea.name for r in results_evening]
        # They should differ because time filtering changes
        assert morning_names != evening_names or len(results_morning) != len(results_evening)
