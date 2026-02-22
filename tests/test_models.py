"""Tests for model interfaces and mock implementations."""

from __future__ import annotations

from reasoning_models_infrastructure.dataset.scenarios import load_scenarios
from reasoning_models_infrastructure.models.base import (
    LLMInterface,
    ModelResponse,
    ReasoningPattern,
    ReasoningStep,
)
from reasoning_models_infrastructure.models.mock_models import (
    MockReasoningModel,
    MockSmallReasoningModel,
    MockStandardModel,
)


class TestModelInterface:
    """Tests for the abstract LLM interface contract."""

    def test_standard_model_is_llm_interface(self) -> None:
        model = MockStandardModel()
        assert isinstance(model, LLMInterface)

    def test_reasoning_model_is_llm_interface(self) -> None:
        model = MockReasoningModel()
        assert isinstance(model, LLMInterface)

    def test_small_reasoning_model_is_llm_interface(self) -> None:
        model = MockSmallReasoningModel()
        assert isinstance(model, LLMInterface)


class TestMockStandardModel:
    """Tests for the standard (GPT-4 class) mock model."""

    def test_model_name(self) -> None:
        model = MockStandardModel()
        assert model.model_name == "mock-standard-gpt4"

    def test_does_not_support_reasoning(self) -> None:
        model = MockStandardModel()
        assert model.supports_reasoning is False

    def test_evaluate_returns_response(self) -> None:
        model = MockStandardModel()
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        response = model.evaluate(prompt, scenarios[0].scenario_id)
        assert isinstance(response, ModelResponse)
        assert response.scenario_id == scenarios[0].scenario_id
        assert response.model_name == model.model_name

    def test_no_reasoning_steps(self) -> None:
        model = MockStandardModel()
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        response = model.evaluate(prompt, scenarios[0].scenario_id)
        assert response.has_reasoning_trace is False
        assert response.reasoning_depth == 0

    def test_has_diagnosis_and_solution(self) -> None:
        model = MockStandardModel()
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        response = model.evaluate(prompt, scenarios[0].scenario_id)
        assert len(response.diagnosis) > 0
        assert len(response.solution_steps) > 0
        assert len(response.commands_suggested) > 0


class TestMockReasoningModel:
    """Tests for the DeepSeek-R1 class reasoning mock model."""

    def test_model_name(self) -> None:
        model = MockReasoningModel()
        assert model.model_name == "mock-reasoning-deepseek-r1"

    def test_supports_reasoning(self) -> None:
        model = MockReasoningModel()
        assert model.supports_reasoning is True

    def test_produces_reasoning_steps(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        response = model.evaluate(prompt, scenarios[0].scenario_id)
        assert response.has_reasoning_trace is True
        assert response.reasoning_depth > 0

    def test_reasoning_steps_have_patterns(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        response = model.evaluate(prompt, scenarios[0].scenario_id)
        for step in response.reasoning_steps:
            assert isinstance(step, ReasoningStep)
            assert isinstance(step.pattern, ReasoningPattern)
            assert step.step_number > 0
            assert len(step.content) > 0

    def test_deeper_reasoning_than_small_model(self) -> None:
        large = MockReasoningModel()
        small = MockSmallReasoningModel()
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        large_response = large.evaluate(prompt, scenarios[0].scenario_id)
        small_response = small.evaluate(prompt, scenarios[0].scenario_id)
        assert large_response.reasoning_depth > small_response.reasoning_depth

    def test_more_commands_than_standard_model(self) -> None:
        reasoning = MockReasoningModel()
        standard = MockStandardModel()
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        r_response = reasoning.evaluate(prompt, scenarios[0].scenario_id)
        s_response = standard.evaluate(prompt, scenarios[0].scenario_id)
        assert len(r_response.commands_suggested) >= len(s_response.commands_suggested)


class TestModelResponse:
    """Tests for ModelResponse serialization and properties."""

    def test_response_roundtrip(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        response = model.evaluate(prompt, scenarios[0].scenario_id)
        data = response.to_dict()
        restored = ModelResponse.from_dict(data)
        assert restored.model_name == response.model_name
        assert restored.scenario_id == response.scenario_id
        assert restored.diagnosis == response.diagnosis
        assert len(restored.reasoning_steps) == len(response.reasoning_steps)

    def test_deterministic_responses(self) -> None:
        model = MockReasoningModel()
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        r1 = model.evaluate(prompt, scenarios[0].scenario_id)
        r2 = model.evaluate(prompt, scenarios[0].scenario_id)
        assert r1.diagnosis == r2.diagnosis
        assert r1.reasoning_depth == r2.reasoning_depth
