"""Tests for evaluation metrics and scoring."""

from __future__ import annotations

from reasoning_models_infrastructure.dataset.scenarios import load_scenarios
from reasoning_models_infrastructure.evaluation.metrics import (
    EvaluationResult,
    evaluate_response,
)
from reasoning_models_infrastructure.evaluation.scorer import (
    aggregate_results,
    compare_models,
)
from reasoning_models_infrastructure.models.mock_models import (
    MockReasoningModel,
    MockSmallReasoningModel,
    MockStandardModel,
)


class TestEvaluationMetrics:
    """Tests for individual metric scoring functions."""

    def test_evaluate_returns_result(self) -> None:
        model = MockStandardModel()
        scenarios = load_scenarios()
        scenario = scenarios[0]
        response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
        result = evaluate_response(response, scenario)
        assert isinstance(result, EvaluationResult)

    def test_scores_bounded_zero_one(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        for scenario in scenarios[:10]:
            response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
            result = evaluate_response(response, scenario)
            assert 0.0 <= result.correctness <= 1.0
            assert 0.0 <= result.reasoning_quality <= 1.0
            assert 0.0 <= result.diagnostic_completeness <= 1.0
            assert 0.0 <= result.actionability <= 1.0
            assert 0.0 <= result.overall <= 1.0

    def test_standard_model_reasoning_quality_neutral(self) -> None:
        model = MockStandardModel()
        scenarios = load_scenarios()
        scenario = scenarios[0]
        response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
        result = evaluate_response(response, scenario)
        assert result.reasoning_quality == 0.5

    def test_custom_weights(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        scenario = scenarios[0]
        response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)

        weights_heavy_correctness = {
            "correctness": 0.8,
            "reasoning_quality": 0.1,
            "diagnostic_completeness": 0.05,
            "actionability": 0.05,
        }
        result = evaluate_response(response, scenario, weights=weights_heavy_correctness)
        assert isinstance(result.overall, float)
        assert result.detail["weights"] == weights_heavy_correctness

    def test_result_serialization(self) -> None:
        model = MockStandardModel()
        scenarios = load_scenarios()
        scenario = scenarios[0]
        response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
        result = evaluate_response(response, scenario)
        data = result.to_dict()
        assert "correctness" in data
        assert "reasoning_quality" in data
        assert "diagnostic_completeness" in data
        assert "actionability" in data
        assert "overall" in data
        assert "detail" in data


class TestAggregateScoring:
    """Tests for aggregate scoring and model comparison."""

    def test_aggregate_results(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()[:10]
        results = []
        for scenario in scenarios:
            response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
            results.append(evaluate_response(response, scenario))
        agg = aggregate_results(results)
        assert agg.model_name == model.model_name
        assert agg.num_scenarios == 10
        assert 0.0 <= agg.mean_overall <= 1.0

    def test_aggregate_with_difficulty_breakdown(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()[:20]
        difficulty_map = {s.scenario_id: s.difficulty for s in scenarios}
        results = []
        for scenario in scenarios:
            response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
            results.append(evaluate_response(response, scenario))
        agg = aggregate_results(results, difficulty_map)
        assert len(agg.scores_by_difficulty) > 0

    def test_compare_models(self) -> None:
        scenarios = load_scenarios()[:10]
        models = [MockStandardModel(), MockReasoningModel(), MockSmallReasoningModel()]
        model_aggs = {}
        for model in models:
            results = []
            for scenario in scenarios:
                response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
                results.append(evaluate_response(response, scenario))
            difficulty_map = {s.scenario_id: s.difficulty for s in scenarios}
            model_aggs[model.model_name] = aggregate_results(results, difficulty_map)

        comparison = compare_models(model_aggs)
        assert "rankings" in comparison
        assert len(comparison["rankings"]) == 3
        assert comparison["rankings"][0]["rank"] == 1
        assert comparison["best_model"] is not None

    def test_reasoning_model_outperforms_standard(self) -> None:
        scenarios = load_scenarios()
        standard = MockStandardModel()
        reasoning = MockReasoningModel()

        std_results = []
        reas_results = []
        for scenario in scenarios:
            prompt = scenario.to_prompt()
            std_results.append(
                evaluate_response(standard.evaluate(prompt, scenario.scenario_id), scenario)
            )
            reas_results.append(
                evaluate_response(reasoning.evaluate(prompt, scenario.scenario_id), scenario)
            )

        std_agg = aggregate_results(std_results)
        reas_agg = aggregate_results(reas_results)
        assert reas_agg.mean_overall > std_agg.mean_overall

    def test_empty_results(self) -> None:
        agg = aggregate_results([])
        assert agg.num_scenarios == 0
        assert agg.mean_overall == 0.0
