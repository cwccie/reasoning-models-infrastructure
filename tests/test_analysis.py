"""Tests for chain-of-thought reasoning analysis."""

from __future__ import annotations

from reasoning_models_infrastructure.analysis.cot_parser import (
    ReasoningAnalysis,
    ReasoningDepthClass,
    analyze_reasoning_trace,
    classify_reasoning_depth,
)
from reasoning_models_infrastructure.dataset.scenarios import load_scenarios
from reasoning_models_infrastructure.models.mock_models import (
    MockReasoningModel,
    MockSmallReasoningModel,
    MockStandardModel,
)


class TestReasoningDepthClassification:
    """Tests for reasoning depth classification."""

    def test_shallow(self) -> None:
        assert classify_reasoning_depth(0) == ReasoningDepthClass.SHALLOW
        assert classify_reasoning_depth(1) == ReasoningDepthClass.SHALLOW
        assert classify_reasoning_depth(2) == ReasoningDepthClass.SHALLOW

    def test_moderate(self) -> None:
        assert classify_reasoning_depth(3) == ReasoningDepthClass.MODERATE
        assert classify_reasoning_depth(5) == ReasoningDepthClass.MODERATE

    def test_deep(self) -> None:
        assert classify_reasoning_depth(6) == ReasoningDepthClass.DEEP
        assert classify_reasoning_depth(10) == ReasoningDepthClass.DEEP


class TestReasoningAnalysis:
    """Tests for full reasoning trace analysis."""

    def test_analyze_reasoning_model(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        response = model.evaluate(scenarios[0].to_prompt(), scenarios[0].scenario_id)
        analysis = analyze_reasoning_trace(response)
        assert isinstance(analysis, ReasoningAnalysis)
        assert analysis.total_steps > 0
        assert analysis.valid_steps <= analysis.total_steps

    def test_pattern_distribution(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        response = model.evaluate(scenarios[0].to_prompt(), scenarios[0].scenario_id)
        analysis = analyze_reasoning_trace(response)
        assert len(analysis.pattern_distribution) > 0
        total_in_dist = sum(analysis.pattern_distribution.values())
        assert total_in_dist == analysis.total_steps

    def test_coherence_score_bounded(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        for scenario in scenarios[:10]:
            response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
            analysis = analyze_reasoning_trace(response)
            assert 0.0 <= analysis.coherence_score <= 1.0

    def test_reasoning_model_deeper_than_small(self) -> None:
        large = MockReasoningModel()
        small = MockSmallReasoningModel()
        scenarios = load_scenarios()
        scenario = scenarios[0]
        large_analysis = analyze_reasoning_trace(
            large.evaluate(scenario.to_prompt(), scenario.scenario_id)
        )
        small_analysis = analyze_reasoning_trace(
            small.evaluate(scenario.to_prompt(), scenario.scenario_id)
        )
        assert large_analysis.total_steps > small_analysis.total_steps
        assert large_analysis.depth_class == ReasoningDepthClass.DEEP

    def test_standard_model_empty_trace(self) -> None:
        model = MockStandardModel()
        scenarios = load_scenarios()
        response = model.evaluate(scenarios[0].to_prompt(), scenarios[0].scenario_id)
        analysis = analyze_reasoning_trace(response)
        assert analysis.total_steps == 0
        assert analysis.coherence_score == 0.0

    def test_analysis_serialization(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        response = model.evaluate(scenarios[0].to_prompt(), scenarios[0].scenario_id)
        analysis = analyze_reasoning_trace(response)
        data = analysis.to_dict()
        assert "total_steps" in data
        assert "pattern_distribution" in data
        assert "coherence_score" in data
        assert "dominant_pattern" in data

    def test_has_verification_pattern(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        # Check across multiple scenarios - at least some should have verification
        found_verification = False
        for scenario in scenarios[:15]:
            response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
            analysis = analyze_reasoning_trace(response)
            if analysis.has_verification:
                found_verification = True
                break
        assert found_verification
