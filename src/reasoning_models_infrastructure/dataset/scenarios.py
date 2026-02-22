"""Infrastructure troubleshooting scenario definitions and loader."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class Difficulty(StrEnum):
    """Scenario difficulty levels."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class ScenarioCategory(StrEnum):
    """Infrastructure domain categories."""

    BGP = "bgp"
    OSPF = "ospf"
    MTU = "mtu"
    DNS = "dns"
    FIREWALL = "firewall"
    LOAD_BALANCER = "load_balancer"
    CERTIFICATE = "certificate"
    DISK = "disk"
    MEMORY = "memory"
    GENERAL_NETWORK = "general_network"
    KUBERNETES = "kubernetes"
    DATABASE = "database"


@dataclass
class Scenario:
    """A single infrastructure troubleshooting scenario.

    Attributes:
        scenario_id: Unique identifier for the scenario.
        title: Short descriptive title.
        category: Infrastructure domain category.
        difficulty: Difficulty classification.
        description: The problem statement presented to the model.
        symptoms: Observable symptoms reported by the operator.
        environment: Relevant environment details (topology, configs, etc).
        ground_truth_diagnosis: The correct root cause.
        ground_truth_solution: The correct remediation steps.
        relevant_commands: Commands that should be checked during diagnosis.
        affected_systems: Systems involved in the issue.
        red_herrings: Misleading indicators that a good model should dismiss.
        tags: Additional classification tags.
    """

    scenario_id: str
    title: str
    category: ScenarioCategory
    difficulty: Difficulty
    description: str
    symptoms: list[str]
    environment: dict[str, Any]
    ground_truth_diagnosis: str
    ground_truth_solution: list[str]
    relevant_commands: list[str]
    affected_systems: list[str]
    red_herrings: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        """Create a Scenario from a dictionary."""
        return cls(
            scenario_id=data["scenario_id"],
            title=data["title"],
            category=ScenarioCategory(data["category"]),
            difficulty=Difficulty(data["difficulty"]),
            description=data["description"],
            symptoms=data["symptoms"],
            environment=data.get("environment", {}),
            ground_truth_diagnosis=data["ground_truth_diagnosis"],
            ground_truth_solution=data["ground_truth_solution"],
            relevant_commands=data["relevant_commands"],
            affected_systems=data["affected_systems"],
            red_herrings=data.get("red_herrings", []),
            tags=data.get("tags", []),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "title": self.title,
            "category": self.category.value,
            "difficulty": self.difficulty.value,
            "description": self.description,
            "symptoms": self.symptoms,
            "environment": self.environment,
            "ground_truth_diagnosis": self.ground_truth_diagnosis,
            "ground_truth_solution": self.ground_truth_solution,
            "relevant_commands": self.relevant_commands,
            "affected_systems": self.affected_systems,
            "red_herrings": self.red_herrings,
            "tags": self.tags,
        }

    def to_prompt(self) -> str:
        """Format as a prompt for model evaluation."""
        lines = [
            f"## Infrastructure Troubleshooting Scenario: {self.title}",
            "",
            self.description,
            "",
            "### Reported Symptoms",
        ]
        for symptom in self.symptoms:
            lines.append(f"- {symptom}")

        if self.environment:
            lines.append("")
            lines.append("### Environment Details")
            for key, value in self.environment.items():
                lines.append(f"- {key}: {value}")

        lines.extend([
            "",
            "### Task",
            "1. Identify the root cause of this issue.",
            "2. Explain your diagnostic reasoning step by step.",
            "3. Provide the specific commands you would run to verify.",
            "4. Recommend the remediation steps.",
        ])
        return "\n".join(lines)


def load_scenarios(path: Path | None = None) -> list[Scenario]:
    """Load scenarios from a JSON fixture file.

    Args:
        path: Path to the scenarios JSON file. Defaults to the bundled fixture.

    Returns:
        List of Scenario objects.
    """
    if path is None:
        path = Path(__file__).parent.parent / "fixtures" / "scenarios.json"
    with open(path) as f:
        data = json.load(f)
    return [Scenario.from_dict(s) for s in data["scenarios"]]


def filter_scenarios(
    scenarios: list[Scenario],
    category: ScenarioCategory | None = None,
    difficulty: Difficulty | None = None,
    tags: list[str] | None = None,
) -> list[Scenario]:
    """Filter scenarios by category, difficulty, or tags.

    Args:
        scenarios: Full list of scenarios.
        category: Filter to this category only.
        difficulty: Filter to this difficulty only.
        tags: Filter to scenarios containing any of these tags.

    Returns:
        Filtered list of scenarios.
    """
    result = scenarios
    if category is not None:
        result = [s for s in result if s.category == category]
    if difficulty is not None:
        result = [s for s in result if s.difficulty == difficulty]
    if tags is not None:
        tag_set = set(tags)
        result = [s for s in result if tag_set.intersection(s.tags)]
    return result
