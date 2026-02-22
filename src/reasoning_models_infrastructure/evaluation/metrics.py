"""Evaluation metrics for infrastructure troubleshooting responses.

Measures four dimensions:
1. Solution correctness - Does the diagnosis match ground truth?
2. Reasoning step quality - Are intermediate reasoning steps valid?
3. Diagnostic completeness - Were all relevant systems checked?
4. Actionability - Are recommended commands correct and executable?
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from reasoning_models_infrastructure.dataset.scenarios import Scenario
from reasoning_models_infrastructure.models.base import ModelResponse


def _normalize_text(text: str) -> str:
    """Normalize text for fuzzy comparison."""
    return " ".join(text.lower().strip().split())


def _keyword_overlap(text_a: str, text_b: str) -> float:
    """Compute Jaccard similarity between keyword sets of two texts.

    Args:
        text_a: First text.
        text_b: Second text.

    Returns:
        Jaccard similarity coefficient between 0.0 and 1.0.
    """
    words_a = set(_normalize_text(text_a).split())
    words_b = set(_normalize_text(text_b).split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


def _command_match_score(suggested: list[str], relevant: list[str]) -> float:
    """Score how well suggested commands cover the relevant command set.

    Uses substring matching to account for command argument variations.

    Args:
        suggested: Commands suggested by the model.
        relevant: Ground truth relevant commands.

    Returns:
        Coverage score between 0.0 and 1.0.
    """
    if not relevant:
        return 1.0
    if not suggested:
        return 0.0

    matched = 0
    for rel_cmd in relevant:
        rel_base = _normalize_text(rel_cmd).split()[0] if rel_cmd.strip() else ""
        for sug_cmd in suggested:
            sug_norm = _normalize_text(sug_cmd)
            if rel_base and rel_base in sug_norm:
                matched += 1
                break

    return matched / len(relevant)


@dataclass
class EvaluationResult:
    """Evaluation scores for a single model response on a scenario.

    Attributes:
        scenario_id: The scenario evaluated.
        model_name: The model that produced the response.
        correctness: How well the diagnosis matches ground truth (0-1).
        reasoning_quality: Fraction of reasoning steps that are valid (0-1).
        diagnostic_completeness: Coverage of relevant systems and commands (0-1).
        actionability: Quality of recommended remediation steps (0-1).
        overall: Weighted composite score (0-1).
        detail: Additional breakdown information.
    """

    scenario_id: str
    model_name: str
    correctness: float
    reasoning_quality: float
    diagnostic_completeness: float
    actionability: float
    overall: float
    detail: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "model_name": self.model_name,
            "correctness": round(self.correctness, 4),
            "reasoning_quality": round(self.reasoning_quality, 4),
            "diagnostic_completeness": round(self.diagnostic_completeness, 4),
            "actionability": round(self.actionability, 4),
            "overall": round(self.overall, 4),
            "detail": self.detail,
        }


def _score_correctness(response: ModelResponse, scenario: Scenario) -> float:
    """Score diagnosis correctness via keyword overlap with ground truth."""
    return _keyword_overlap(response.diagnosis, scenario.ground_truth_diagnosis)


def _score_reasoning_quality(response: ModelResponse) -> float:
    """Score reasoning step quality as fraction of valid steps.

    Returns 0.5 (neutral) for models without reasoning traces, reflecting
    that no reasoning is neither good nor bad.
    """
    if not response.reasoning_steps:
        return 0.5
    valid_count = sum(1 for step in response.reasoning_steps if step.is_valid)
    return valid_count / len(response.reasoning_steps)


def _score_diagnostic_completeness(response: ModelResponse, scenario: Scenario) -> float:
    """Score how completely the model investigated relevant systems.

    Combines command coverage and system coverage.
    """
    cmd_score = _command_match_score(response.commands_suggested, scenario.relevant_commands)

    suggested_text = " ".join(response.commands_suggested + response.solution_steps).lower()
    systems_covered = 0
    for system in scenario.affected_systems:
        system_words = set(system.lower().split())
        if any(w in suggested_text for w in system_words):
            systems_covered += 1

    system_score = systems_covered / len(scenario.affected_systems) if scenario.affected_systems else 1.0

    return float(np.mean([cmd_score, system_score]))


def _score_actionability(response: ModelResponse, scenario: Scenario) -> float:
    """Score whether remediation steps are specific and executable.

    Evaluates overlap between model's solution steps and ground truth solution.
    """
    if not response.solution_steps:
        return 0.0

    step_scores: list[float] = []
    for model_step in response.solution_steps:
        best_match = max(
            (_keyword_overlap(model_step, gt_step) for gt_step in scenario.ground_truth_solution),
            default=0.0,
        )
        step_scores.append(best_match)

    coverage_scores: list[float] = []
    for gt_step in scenario.ground_truth_solution:
        best_match = max(
            (_keyword_overlap(gt_step, model_step) for model_step in response.solution_steps),
            default=0.0,
        )
        coverage_scores.append(best_match)

    precision = float(np.mean(step_scores)) if step_scores else 0.0
    recall = float(np.mean(coverage_scores)) if coverage_scores else 0.0

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_response(
    response: ModelResponse,
    scenario: Scenario,
    weights: dict[str, float] | None = None,
) -> EvaluationResult:
    """Evaluate a model response against a scenario's ground truth.

    Args:
        response: The model's response to evaluate.
        scenario: The scenario with ground truth.
        weights: Optional metric weights. Defaults to equal weighting.

    Returns:
        EvaluationResult with all metric scores.
    """
    if weights is None:
        weights = {
            "correctness": 0.35,
            "reasoning_quality": 0.25,
            "diagnostic_completeness": 0.20,
            "actionability": 0.20,
        }

    correctness = _score_correctness(response, scenario)
    reasoning_quality = _score_reasoning_quality(response)
    diagnostic_completeness = _score_diagnostic_completeness(response, scenario)
    actionability = _score_actionability(response, scenario)

    overall = (
        weights["correctness"] * correctness
        + weights["reasoning_quality"] * reasoning_quality
        + weights["diagnostic_completeness"] * diagnostic_completeness
        + weights["actionability"] * actionability
    )

    detail = {
        "diagnosis_keyword_overlap": round(correctness, 4),
        "valid_reasoning_steps": sum(1 for s in response.reasoning_steps if s.is_valid),
        "total_reasoning_steps": len(response.reasoning_steps),
        "commands_matched": _command_match_score(
            response.commands_suggested, scenario.relevant_commands
        ),
        "systems_referenced": len(scenario.affected_systems),
        "weights": weights,
    }

    return EvaluationResult(
        scenario_id=scenario.scenario_id,
        model_name=response.model_name,
        correctness=correctness,
        reasoning_quality=reasoning_quality,
        diagnostic_completeness=diagnostic_completeness,
        actionability=actionability,
        overall=overall,
        detail=detail,
    )
