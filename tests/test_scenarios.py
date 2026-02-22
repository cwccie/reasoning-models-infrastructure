"""Tests for scenario dataset loading and filtering."""

from __future__ import annotations

from pathlib import Path

from reasoning_models_infrastructure.dataset.scenarios import (
    Difficulty,
    Scenario,
    ScenarioCategory,
    filter_scenarios,
    load_scenarios,
)


class TestScenarioLoading:
    """Tests for loading scenarios from the fixture file."""

    def test_load_scenarios_returns_list(self) -> None:
        scenarios = load_scenarios()
        assert isinstance(scenarios, list)
        assert len(scenarios) > 0

    def test_load_scenarios_count(self) -> None:
        scenarios = load_scenarios()
        assert len(scenarios) >= 50

    def test_scenario_has_required_fields(self) -> None:
        scenarios = load_scenarios()
        scenario = scenarios[0]
        assert scenario.scenario_id
        assert scenario.title
        assert isinstance(scenario.category, ScenarioCategory)
        assert isinstance(scenario.difficulty, Difficulty)
        assert scenario.description
        assert len(scenario.symptoms) > 0
        assert scenario.ground_truth_diagnosis
        assert len(scenario.ground_truth_solution) > 0
        assert len(scenario.relevant_commands) > 0
        assert len(scenario.affected_systems) > 0

    def test_all_categories_represented(self) -> None:
        scenarios = load_scenarios()
        categories = {s.category for s in scenarios}
        expected = {
            ScenarioCategory.BGP,
            ScenarioCategory.OSPF,
            ScenarioCategory.MTU,
            ScenarioCategory.DNS,
            ScenarioCategory.FIREWALL,
            ScenarioCategory.LOAD_BALANCER,
            ScenarioCategory.CERTIFICATE,
            ScenarioCategory.DISK,
            ScenarioCategory.MEMORY,
        }
        assert expected.issubset(categories)

    def test_all_difficulties_represented(self) -> None:
        scenarios = load_scenarios()
        difficulties = {s.difficulty for s in scenarios}
        assert difficulties == {Difficulty.SIMPLE, Difficulty.MODERATE, Difficulty.COMPLEX}

    def test_scenario_roundtrip_serialization(self) -> None:
        scenarios = load_scenarios()
        scenario = scenarios[0]
        data = scenario.to_dict()
        restored = Scenario.from_dict(data)
        assert restored.scenario_id == scenario.scenario_id
        assert restored.title == scenario.title
        assert restored.category == scenario.category
        assert restored.difficulty == scenario.difficulty

    def test_scenario_to_prompt_format(self) -> None:
        scenarios = load_scenarios()
        prompt = scenarios[0].to_prompt()
        assert "## Infrastructure Troubleshooting Scenario" in prompt
        assert "### Reported Symptoms" in prompt
        assert "### Task" in prompt
        assert "root cause" in prompt.lower()

    def test_load_from_custom_path(self) -> None:
        default_path = (
            Path(__file__).parent.parent
            / "src"
            / "reasoning_models_infrastructure"
            / "fixtures"
            / "scenarios.json"
        )
        scenarios = load_scenarios(default_path)
        assert len(scenarios) >= 50


class TestScenarioFiltering:
    """Tests for filtering scenarios by category, difficulty, and tags."""

    def test_filter_by_category(self) -> None:
        scenarios = load_scenarios()
        bgp_only = filter_scenarios(scenarios, category=ScenarioCategory.BGP)
        assert len(bgp_only) > 0
        assert all(s.category == ScenarioCategory.BGP for s in bgp_only)

    def test_filter_by_difficulty(self) -> None:
        scenarios = load_scenarios()
        simple_only = filter_scenarios(scenarios, difficulty=Difficulty.SIMPLE)
        assert len(simple_only) > 0
        assert all(s.difficulty == Difficulty.SIMPLE for s in simple_only)

    def test_filter_by_tags(self) -> None:
        scenarios = load_scenarios()
        routing = filter_scenarios(scenarios, tags=["routing"])
        assert len(routing) > 0
        assert all(any("routing" in t for t in s.tags) for s in routing)

    def test_filter_combined(self) -> None:
        scenarios = load_scenarios()
        result = filter_scenarios(
            scenarios,
            category=ScenarioCategory.BGP,
            difficulty=Difficulty.SIMPLE,
        )
        assert all(
            s.category == ScenarioCategory.BGP and s.difficulty == Difficulty.SIMPLE
            for s in result
        )

    def test_filter_no_match(self) -> None:
        scenarios = load_scenarios()
        result = filter_scenarios(scenarios, tags=["nonexistent_tag_xyz"])
        assert len(result) == 0
