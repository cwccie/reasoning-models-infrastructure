"""Abstract LLM interface and response types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ReasoningPattern(StrEnum):
    """Classification of reasoning patterns observed in chain-of-thought."""

    HYPOTHESIS_TEST = "hypothesis_test"
    ELIMINATION = "elimination"
    ANALOGY = "analogy"
    DECOMPOSITION = "decomposition"
    VERIFICATION = "verification"
    BACKTRACKING = "backtracking"


@dataclass
class ReasoningStep:
    """A single step in a chain-of-thought reasoning trace.

    Attributes:
        step_number: Sequential position in the reasoning chain.
        content: The text content of this reasoning step.
        pattern: The reasoning pattern this step exemplifies.
        is_valid: Whether this step is logically sound.
        references_evidence: Whether this step cites specific symptoms or data.
    """

    step_number: int
    content: str
    pattern: ReasoningPattern
    is_valid: bool = True
    references_evidence: bool = False


@dataclass
class ModelResponse:
    """Complete response from a model evaluation.

    Attributes:
        model_name: Identifier for the model that produced this response.
        scenario_id: The scenario this response addresses.
        diagnosis: The model's identified root cause.
        solution_steps: The model's recommended remediation steps.
        commands_suggested: Diagnostic commands the model recommended.
        reasoning_steps: Chain-of-thought steps (empty for standard models).
        raw_output: The full unprocessed model output.
        metadata: Additional response metadata (latency, tokens, etc).
    """

    model_name: str
    scenario_id: str
    diagnosis: str
    solution_steps: list[str]
    commands_suggested: list[str]
    reasoning_steps: list[ReasoningStep] = field(default_factory=list)
    raw_output: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_reasoning_trace(self) -> bool:
        """Whether this response includes chain-of-thought reasoning."""
        return len(self.reasoning_steps) > 0

    @property
    def reasoning_depth(self) -> int:
        """Number of reasoning steps in the chain-of-thought."""
        return len(self.reasoning_steps)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "model_name": self.model_name,
            "scenario_id": self.scenario_id,
            "diagnosis": self.diagnosis,
            "solution_steps": self.solution_steps,
            "commands_suggested": self.commands_suggested,
            "reasoning_steps": [
                {
                    "step_number": s.step_number,
                    "content": s.content,
                    "pattern": s.pattern.value,
                    "is_valid": s.is_valid,
                    "references_evidence": s.references_evidence,
                }
                for s in self.reasoning_steps
            ],
            "raw_output": self.raw_output,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelResponse:
        """Deserialize from dictionary."""
        reasoning_steps = [
            ReasoningStep(
                step_number=s["step_number"],
                content=s["content"],
                pattern=ReasoningPattern(s["pattern"]),
                is_valid=s.get("is_valid", True),
                references_evidence=s.get("references_evidence", False),
            )
            for s in data.get("reasoning_steps", [])
        ]
        return cls(
            model_name=data["model_name"],
            scenario_id=data["scenario_id"],
            diagnosis=data["diagnosis"],
            solution_steps=data["solution_steps"],
            commands_suggested=data["commands_suggested"],
            reasoning_steps=reasoning_steps,
            raw_output=data.get("raw_output", ""),
            metadata=data.get("metadata", {}),
        )


class LLMInterface(ABC):
    """Abstract interface for language model evaluation.

    Subclasses implement the evaluate method to process an infrastructure
    troubleshooting scenario and return a structured response.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model identifier."""

    @property
    @abstractmethod
    def supports_reasoning(self) -> bool:
        """Whether this model produces chain-of-thought reasoning traces."""

    @abstractmethod
    def evaluate(self, prompt: str, scenario_id: str) -> ModelResponse:
        """Evaluate a troubleshooting scenario.

        Args:
            prompt: The formatted scenario prompt text.
            scenario_id: Identifier for the scenario being evaluated.

        Returns:
            A ModelResponse with the model's diagnosis and reasoning.
        """
