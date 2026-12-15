"""
Tests for the four interpretation sections and their integration with the
birth-chart and ML prediction pipeline.
"""

import pytest
import datetime

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_chart():
    """Representative chart dict matching the ML pipeline's expected schema."""
    return {
        "sun_sign":        "Leo",
        "moon_sign":       "Aries",
        "mercury_sign":    "Leo",
        "venus_sign":      "Cancer",
        "mars_sign":       "Sagittarius",
        "jupiter_sign":    "Aries",
        "saturn_sign":     "Capricorn",
        "ascendant_sign":  "Leo",
        "sun_house":       1,
        "moon_house":      9,
        "mercury_house":   1,
        "venus_house":     12,
        "mars_house":      5,
        "jupiter_house":   9,
        "saturn_house":    6,
        "fire_count":      5,
        "earth_count":     1,
        "air_count":       0,
        "water_count":     1,
        "cardinal_count":  2,
        "fixed_count":     2,
        "mutable_count":   3,
        "sun_moon_same_element":   1,
        "venus_mars_same_element": 0,
        "dominant_element":  "Fire",
        "dominant_modality": "Mutable",
        "element_distribution":  {"Fire": 5, "Earth": 1, "Air": 0, "Water": 1},
        "modality_distribution": {"Cardinal": 2, "Fixed": 2, "Mutable": 3},
    }


@pytest.fixture
def water_chart():
    """Water-dominant chart for variety testing."""
    return {
        "sun_sign":        "Cancer",
        "moon_sign":       "Scorpio",
        "mercury_sign":    "Pisces",
        "venus_sign":      "Cancer",
        "mars_sign":       "Scorpio",
        "jupiter_sign":    "Pisces",
        "saturn_sign":     "Cancer",
        "ascendant_sign":  "Pisces",
        "sun_house":       4,
        "moon_house":      8,
        "mercury_house":   12,
        "venus_house":     4,
        "mars_house":      8,
        "jupiter_house":   12,
        "saturn_house":    4,
        "fire_count":      0,
        "earth_count":     0,
        "air_count":       0,
        "water_count":     7,
        "cardinal_count":  3,
        "fixed_count":     2,
        "mutable_count":   2,
        "sun_moon_same_element":   1,
        "venus_mars_same_element": 1,
        "dominant_element":  "Water",
        "dominant_modality": "Cardinal",
        "element_distribution":  {"Fire": 0, "Earth": 0, "Air": 0, "Water": 7},
        "modality_distribution": {"Cardinal": 3, "Fixed": 2, "Mutable": 2},
    }


@pytest.fixture
def sample_prediction():
    return {
        "predicted_category": "Career",
        "confidence":         0.72,
        "probabilities": {
            "Career":        0.72,
            "Personality":   0.15,
            "Relationships": 0.08,
            "General":       0.05,
        },
        "model_used": "xgboost",
    }


@pytest.fixture
def minimal_chart():
    """Chart with only the bare minimum fields — tests graceful degradation."""
    return {
        "sun_sign":  "Gemini",
        "moon_sign": "Libra",
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. All four sections are generated
# ─────────────────────────────────────────────────────────────────────────────

class TestFourSectionsGenerated:
    def test_personality_keys(self, sample_chart, sample_prediction):
        from src.astrology.interpretation import generate_personality_analysis
        result = generate_personality_analysis(sample_chart, sample_prediction)
        assert "summary" in result
        assert "strengths" in result
        assert "challenges" in result
        assert "growth_suggestions" in result

    def test_career_keys(self, sample_chart, sample_prediction):
        from src.astrology.interpretation import generate_career_guidance
        result = generate_career_guidance(sample_chart, sample_prediction)
        assert "work_style" in result
        assert "strengths" in result
        assert "career_fields" in result
        assert "skills_to_develop" in result
        assert "next_steps" in result

    def test_relationship_keys(self, sample_chart, sample_prediction):
        from src.astrology.interpretation import generate_relationship_analysis
        result = generate_relationship_analysis(sample_chart, sample_prediction)
        assert "communication_style" in result
        assert "emotional_needs" in result
        assert "strengths" in result
        assert "areas_for_growth" in result
        assert "suggestions" in result

    def test_advice_keys(self, sample_chart, sample_prediction):
        from src.astrology.interpretation import (
            generate_personality_analysis,
            generate_career_guidance,
            generate_relationship_analysis,
            generate_personalized_advice,
        )
        p = generate_personality_analysis(sample_chart, sample_prediction)
        c = generate_career_guidance(sample_chart, sample_prediction)
        r = generate_relationship_analysis(sample_chart, sample_prediction)
        result = generate_personalized_advice(sample_chart, sample_prediction, p, c, r)
        assert "personal_growth" in result
        assert "career_actions" in result
        assert "relationship_tips" in result
        assert "immediate_actions" in result


# ─────────────────────────────────────────────────────────────────────────────
# 2. Valid birth details produce expected chart structure
# ─────────────────────────────────────────────────────────────────────────────

class TestBirthChartStructure:
    def test_chart_has_planets(self):
        from src.astrology.birth_chart import generate_birth_chart
        chart = generate_birth_chart(
            birth_date=datetime.date(1998, 5, 15),
            birth_time=datetime.time(14, 30),
            city="london",
        )
        assert chart.error is None
        assert "Sun" in chart.planets
        assert "Moon" in chart.planets
        assert chart.planets["Sun"]["sign"] in [
            "Aries","Taurus","Gemini","Cancer","Leo","Virgo",
            "Libra","Scorpio","Sagittarius","Capricorn","Aquarius","Pisces",
        ]

    def test_to_dict_contains_required_ml_features(self):
        from src.astrology.birth_chart import generate_birth_chart
        chart = generate_birth_chart(
            birth_date=datetime.date(1990, 3, 21),
            birth_time=datetime.time(12, 0),
            city="delhi",
        )
        d = chart.to_dict()
        required = [
            "sun_sign", "moon_sign", "venus_sign", "mars_sign",
            "mercury_sign", "jupiter_sign", "saturn_sign", "ascendant_sign",
            "dominant_element", "dominant_modality",
            "sun_moon_same_element", "venus_mars_same_element",
        ]
        for k in required:
            assert k in d, f"Missing key: {k}"

    def test_chart_without_time_uses_noon(self):
        from src.astrology.birth_chart import generate_birth_chart
        chart = generate_birth_chart(
            birth_date=datetime.date(1985, 7, 10),
            city="mumbai",
        )
        assert chart.error is None
        assert any("noon" in w.lower() or "12:00" in w.lower() for w in chart.warnings)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Missing / unavailable chart features do not crash
# ─────────────────────────────────────────────────────────────────────────────

class TestMissingFeatureGraceDegradation:
    def test_personality_with_minimal_chart(self, minimal_chart):
        from src.astrology.interpretation import generate_personality_analysis
        result = generate_personality_analysis(minimal_chart)
        assert isinstance(result["summary"], str)
        assert len(result["summary"]) > 20

    def test_career_with_minimal_chart(self, minimal_chart):
        from src.astrology.interpretation import generate_career_guidance
        result = generate_career_guidance(minimal_chart)
        assert isinstance(result["work_style"], str)
        assert isinstance(result["career_fields"], list)

    def test_relationship_with_minimal_chart(self, minimal_chart):
        from src.astrology.interpretation import generate_relationship_analysis
        result = generate_relationship_analysis(minimal_chart)
        assert isinstance(result["communication_style"], str)

    def test_advice_with_minimal_chart(self, minimal_chart):
        from src.astrology.interpretation import (
            generate_personality_analysis, generate_career_guidance,
            generate_relationship_analysis, generate_personalized_advice,
        )
        p = generate_personality_analysis(minimal_chart)
        c = generate_career_guidance(minimal_chart)
        r = generate_relationship_analysis(minimal_chart)
        adv = generate_personalized_advice(minimal_chart, None, p, c, r)
        assert isinstance(adv["immediate_actions"], list)
        assert len(adv["immediate_actions"]) >= 1

    def test_no_ascendant_does_not_crash(self):
        from src.astrology.interpretation import generate_personality_analysis
        chart = {"sun_sign": "Aries", "moon_sign": "Taurus"}  # no ascendant_sign
        result = generate_personality_analysis(chart)
        assert "summary" in result

    def test_missing_element_distribution_uses_sign_fallback(self, minimal_chart):
        from src.astrology.interpretation import generate_career_guidance
        result = generate_career_guidance(minimal_chart)
        # Must complete without raising KeyError
        assert "career_fields" in result


# ─────────────────────────────────────────────────────────────────────────────
# 4. ML prediction pipeline still works
# ─────────────────────────────────────────────────────────────────────────────

class TestMLPipelineIntact:
    def test_predict_xgboost(self, sample_chart):
        from src.ml.predict import predict
        res = predict("xgboost", sample_chart)
        assert res["predicted_category"] in ["Personality", "Career", "Relationships", "General"]
        assert 0.0 <= res["confidence"] <= 1.0
        assert len(res["probabilities"]) == 4

    def test_predict_random_forest(self, sample_chart):
        from src.ml.predict import predict
        res = predict("random_forest", sample_chart)
        assert "predicted_category" in res
        assert sum(res["probabilities"].values()) == pytest.approx(1.0, rel=1e-2)

    def test_no_shap_import(self):
        """Verify SHAP package is not imported anywhere in the session."""
        import sys
        # Check that the 'shap' top-level package itself is not loaded
        assert "shap" not in sys.modules, "The 'shap' package should not be imported"
        # Also verify the interpretation module has no shap reference
        import src.astrology.interpretation as interp
        import inspect
        src_code = inspect.getsource(interp)
        assert "import shap" not in src_code.lower()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Sections use current chart, not stale data
# ─────────────────────────────────────────────────────────────────────────────

class TestChartIsolation:
    def test_different_charts_produce_different_summaries(self, sample_chart, water_chart):
        from src.astrology.interpretation import generate_personality_analysis
        r1 = generate_personality_analysis(sample_chart)
        r2 = generate_personality_analysis(water_chart)
        # Summaries must differ because sun signs differ
        assert r1["summary"] != r2["summary"]

    def test_different_charts_produce_different_career_fields(self, sample_chart, water_chart):
        from src.astrology.interpretation import generate_career_guidance
        c1 = generate_career_guidance(sample_chart)
        c2 = generate_career_guidance(water_chart)
        assert c1["career_fields"] != c2["career_fields"]


# ─────────────────────────────────────────────────────────────────────────────
# 6. Repeated requests with same input produce consistent interpretations
# ─────────────────────────────────────────────────────────────────────────────

class TestDeterminism:
    def test_personality_is_deterministic(self, sample_chart, sample_prediction):
        from src.astrology.interpretation import generate_personality_analysis
        r1 = generate_personality_analysis(sample_chart, sample_prediction)
        r2 = generate_personality_analysis(sample_chart, sample_prediction)
        assert r1["summary"] == r2["summary"]
        assert r1["strengths"] == r2["strengths"]

    def test_career_is_deterministic(self, sample_chart):
        from src.astrology.interpretation import generate_career_guidance
        c1 = generate_career_guidance(sample_chart)
        c2 = generate_career_guidance(sample_chart)
        assert c1["work_style"] == c2["work_style"]
        assert c1["career_fields"] == c2["career_fields"]

    def test_relationship_is_deterministic(self, sample_chart):
        from src.astrology.interpretation import generate_relationship_analysis
        r1 = generate_relationship_analysis(sample_chart)
        r2 = generate_relationship_analysis(sample_chart)
        assert r1["communication_style"] == r2["communication_style"]


# ─────────────────────────────────────────────────────────────────────────────
# 7. Empty / invalid inputs handled properly
# ─────────────────────────────────────────────────────────────────────────────

class TestInvalidInputHandling:
    def test_empty_chart_does_not_crash(self):
        from src.astrology.interpretation import generate_personality_analysis
        result = generate_personality_analysis({})
        assert isinstance(result["summary"], str)

    def test_none_prediction_accepted(self, sample_chart):
        from src.astrology.interpretation import generate_personality_analysis
        result = generate_personality_analysis(sample_chart, None)
        assert "summary" in result

    def test_legacy_generate_interpretation_wrapper(self, sample_chart):
        from src.astrology.interpretation import generate_interpretation
        for cat in ["Personality", "Career", "Relationships", "General"]:
            text = generate_interpretation(cat, sample_chart)
            assert isinstance(text, str)
            assert len(text) > 20

    def test_unknown_sign_falls_back_gracefully(self):
        from src.astrology.interpretation import generate_personality_analysis
        chart = {"sun_sign": "Ophiuchus", "moon_sign": "Leo"}
        result = generate_personality_analysis(chart)
        assert "summary" in result  # Must not raise

    def test_validate_birth_date_rejects_future(self):
        from src.data.validation import validate_birth_date
        import datetime
        future_date = datetime.date.today().replace(year=datetime.date.today().year + 1)
        valid, msg = validate_birth_date(future_date)
        assert not valid

    def test_validate_birth_date_accepts_valid(self):
        from src.data.validation import validate_birth_date
        import datetime
        valid, msg = validate_birth_date(datetime.date(1990, 6, 15))
        assert valid


# ─────────────────────────────────────────────────────────────────────────────
# 8. SHAP remains absent
# ─────────────────────────────────────────────────────────────────────────────

class TestSHAPAbsent:
    def test_shap_not_in_requirements(self):
        import os
        req_path = os.path.join(
            os.path.dirname(__file__), "..", "requirements.txt"
        )
        if os.path.exists(req_path):
            with open(req_path) as f:
                content = f.read().lower()
            assert "shap" not in content

    def test_explainability_module_deleted(self):
        import os
        exp_path = os.path.join(
            os.path.dirname(__file__), "..", "src", "explainability"
        )
        assert not os.path.exists(exp_path), "src/explainability/ should have been deleted"

    def test_shap_pages_deleted(self):
        import os
        pages_dir = os.path.join(os.path.dirname(__file__), "..", "pages")
        for name in ["4_SHAP_Explanation.py", "3_Model_Comparison.py",
                     "5_Personalized_Recommendations.py", "6_Feedback_History.py"]:
            assert not os.path.exists(os.path.join(pages_dir, name)), f"{name} should be deleted"
