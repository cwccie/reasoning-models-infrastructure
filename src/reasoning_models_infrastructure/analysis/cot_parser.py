"""Chain-of-thought reasoning trace analysis.

Parses reasoning traces from model responses to identify patterns,
measure depth, and classify the reasoning approach used.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from reasoning_models_infrastructure.models.base import (
    ModelResponse,
    ReasoningPattern,
    ReasoningStep,
)


class ReasoningDepthClass:
    """Classification of reasoning depth."""

    SHALLOW = "shallow"
    MODERATE = "moderate"
    DEEP = "deep"


@dataclass
class ReasoningAnalysis:
    """Analysis results for a model's reasoning trace.

    Attributes:
        model_name: The model that produced the trace.
        scenario_id: The scenario addressed.
        total_steps: Number of reasoning steps.
        valid_steps: Number of logically valid steps.
        evidence_grounded_steps: Steps that reference specific evidence.
        pattern_distribution: Count of each reasoning pattern type.
        dominant_pattern: The most frequently used pattern.
        depth_class: Classification of reasoning depth.
        has_backtracking: Whether the model revised earlier conclusions.
        has_verification: Whether the model verified its conclusions.
        coherence_score: How well steps follow logically from each other.
    """

    model_name: str
    scenario_id: str
    total_steps: int
    valid_steps: int
    evidence_grounded_steps: int
    pattern_distribution: dict[str, int]
    dominant_pattern: str
    depth_class: str
    has_backtracking: bool
    has_verification: bool
    coherence_score: float
    step_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "model_name": self.model_name,
            "scenario_id": self.scenario_id,
            "total_steps": self.total_steps,
            "valid_steps": self.valid_steps,
            "evidence_grounded_steps": self.evidence_grounded_steps,
            "pattern_distribution": self.pattern_distribution,
            "dominant_pattern": self.dominant_pattern,
            "depth_class": self.depth_class,
            "has_backtracking": self.has_backtracking,
            "has_verification": self.has_verification,
            "coherence_score": round(self.coherence_score, 4),
        }


def classify_reasoning_depth(num_steps: int) -> str:
    """Classify reasoning depth based on step count.

    Args:
        num_steps: Number of reasoning steps in the trace.

    Returns:
        Depth classification string.
    """
    if num_steps <= 2:
        return ReasoningDepthClass.SHALLOW
    elif num_steps <= 5:
        return ReasoningDepthClass.MODERATE
    else:
        return ReasoningDepthClass.DEEP


def _compute_coherence(steps: list[ReasoningStep]) -> float:
    """Compute a coherence score for the reasoning chain.

    Measures how well the reasoning flows by checking:
    - Valid steps contribute positively
    - Evidence-grounded steps contribute positively
    - Pattern variety indicates systematic analysis

    Args:
        steps: The reasoning steps to analyze.

    Returns:
        Coherence score between 0.0 and 1.0.
    """
    if not steps:
        return 0.0

    validity_ratio = sum(1 for s in steps if s.is_valid) / len(steps)
    evidence_ratio = sum(1 for s in steps if s.references_evidence) / len(steps)

    unique_patterns = len({s.pattern for s in steps})
    total_patterns = len(ReasoningPattern)
    diversity_ratio = min(unique_patterns / max(total_patterns * 0.5, 1), 1.0)

    return 0.5 * validity_ratio + 0.3 * evidence_ratio + 0.2 * diversity_ratio


def analyze_reasoning_trace(response: ModelResponse) -> ReasoningAnalysis:
    """Analyze the reasoning trace from a model response.

    Extracts patterns, measures depth, and computes quality metrics
    for the chain-of-thought reasoning in the response.

    Args:
        response: A model response containing reasoning steps.

    Returns:
        ReasoningAnalysis with detailed breakdown of the reasoning trace.
    """
    steps = response.reasoning_steps

    pattern_counter: Counter[str] = Counter()
    for step in steps:
        pattern_counter[step.pattern.value] += 1

    dominant = pattern_counter.most_common(1)[0][0] if pattern_counter else "none"

    has_backtracking = any(
        s.pattern == ReasoningPattern.BACKTRACKING for s in steps
    )
    has_verification = any(
        s.pattern == ReasoningPattern.VERIFICATION for s in steps
    )

    coherence = _compute_coherence(steps)

    step_details = [
        {
            "step": s.step_number,
            "pattern": s.pattern.value,
            "valid": s.is_valid,
            "evidence": s.references_evidence,
        }
        for s in steps
    ]

    return ReasoningAnalysis(
        model_name=response.model_name,
        scenario_id=response.scenario_id,
        total_steps=len(steps),
        valid_steps=sum(1 for s in steps if s.is_valid),
        evidence_grounded_steps=sum(1 for s in steps if s.references_evidence),
        pattern_distribution=dict(pattern_counter),
        dominant_pattern=dominant,
        depth_class=classify_reasoning_depth(len(steps)),
        has_backtracking=has_backtracking,
        has_verification=has_verification,
        coherence_score=coherence,
        step_details=step_details,
    )
