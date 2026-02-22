"""Aggregate scoring and model comparison utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from reasoning_models_infrastructure.dataset.scenarios import Difficulty
from reasoning_models_infrastructure.evaluation.metrics import EvaluationResult


@dataclass
class AggregateScores:
    """Aggregated evaluation scores for a model across scenarios.

    Attributes:
        model_name: The model identifier.
        num_scenarios: Number of scenarios evaluated.
        mean_correctness: Average correctness score.
        mean_reasoning_quality: Average reasoning quality score.
        mean_diagnostic_completeness: Average diagnostic completeness.
        mean_actionability: Average actionability score.
        mean_overall: Average overall composite score.
        std_overall: Standard deviation of overall scores.
        scores_by_difficulty: Mean overall score broken down by difficulty.
    """

    model_name: str
    num_scenarios: int
    mean_correctness: float
    mean_reasoning_quality: float
    mean_diagnostic_completeness: float
    mean_actionability: float
    mean_overall: float
    std_overall: float
    scores_by_difficulty: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "model_name": self.model_name,
            "num_scenarios": self.num_scenarios,
            "mean_correctness": round(self.mean_correctness, 4),
            "mean_reasoning_quality": round(self.mean_reasoning_quality, 4),
            "mean_diagnostic_completeness": round(self.mean_diagnostic_completeness, 4),
            "mean_actionability": round(self.mean_actionability, 4),
            "mean_overall": round(self.mean_overall, 4),
            "std_overall": round(self.std_overall, 4),
            "scores_by_difficulty": {
                k: round(v, 4) for k, v in self.scores_by_difficulty.items()
            },
        }


def aggregate_results(
    results: list[EvaluationResult],
    difficulty_map: dict[str, Difficulty] | None = None,
) -> AggregateScores:
    """Compute aggregate scores from individual evaluation results.

    Args:
        results: List of per-scenario evaluation results.
        difficulty_map: Mapping from scenario_id to Difficulty for breakdown.

    Returns:
        AggregateScores with mean and per-difficulty statistics.
    """
    if not results:
        return AggregateScores(
            model_name="unknown",
            num_scenarios=0,
            mean_correctness=0.0,
            mean_reasoning_quality=0.0,
            mean_diagnostic_completeness=0.0,
            mean_actionability=0.0,
            mean_overall=0.0,
            std_overall=0.0,
            scores_by_difficulty={},
        )

    model_name = results[0].model_name
    correctness_vals = np.array([r.correctness for r in results])
    rq_vals = np.array([r.reasoning_quality for r in results])
    dc_vals = np.array([r.diagnostic_completeness for r in results])
    act_vals = np.array([r.actionability for r in results])
    overall_vals = np.array([r.overall for r in results])

    scores_by_difficulty: dict[str, float] = {}
    if difficulty_map:
        for diff in Difficulty:
            diff_results = [
                r for r in results if difficulty_map.get(r.scenario_id) == diff
            ]
            if diff_results:
                scores_by_difficulty[diff.value] = float(
                    np.mean([r.overall for r in diff_results])
                )

    return AggregateScores(
        model_name=model_name,
        num_scenarios=len(results),
        mean_correctness=float(np.mean(correctness_vals)),
        mean_reasoning_quality=float(np.mean(rq_vals)),
        mean_diagnostic_completeness=float(np.mean(dc_vals)),
        mean_actionability=float(np.mean(act_vals)),
        mean_overall=float(np.mean(overall_vals)),
        std_overall=float(np.std(overall_vals)),
        scores_by_difficulty=scores_by_difficulty,
    )


def compare_models(
    model_scores: dict[str, AggregateScores],
) -> dict[str, Any]:
    """Compare multiple models and produce a ranked comparison.

    Args:
        model_scores: Mapping from model name to aggregate scores.

    Returns:
        Comparison report as a dictionary with rankings and deltas.
    """
    ranked = sorted(
        model_scores.values(),
        key=lambda s: s.mean_overall,
        reverse=True,
    )

    rankings: list[dict[str, Any]] = []
    for rank, scores in enumerate(ranked, 1):
        entry: dict[str, Any] = {
            "rank": rank,
            "model_name": scores.model_name,
            "mean_overall": round(scores.mean_overall, 4),
            "mean_correctness": round(scores.mean_correctness, 4),
            "mean_reasoning_quality": round(scores.mean_reasoning_quality, 4),
            "num_scenarios": scores.num_scenarios,
        }
        if rank > 1:
            delta = ranked[0].mean_overall - scores.mean_overall
            entry["delta_from_best"] = round(delta, 4)
        rankings.append(entry)

    difficulty_comparison: dict[str, dict[str, float]] = {}
    for diff in Difficulty:
        diff_key = diff.value
        difficulty_comparison[diff_key] = {}
        for scores in ranked:
            if diff_key in scores.scores_by_difficulty:
                difficulty_comparison[diff_key][scores.model_name] = round(
                    scores.scores_by_difficulty[diff_key], 4
                )

    return {
        "rankings": rankings,
        "difficulty_comparison": difficulty_comparison,
        "best_model": ranked[0].model_name if ranked else None,
        "num_models": len(ranked),
    }
