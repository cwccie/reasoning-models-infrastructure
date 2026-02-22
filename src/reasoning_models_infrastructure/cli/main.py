"""CLI entry point for the reasoning model evaluation framework.

Commands:
    run      -- Run evaluation of mock models against scenario dataset
    analyze  -- Analyze chain-of-thought reasoning traces
    report   -- Generate comparison report across models
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click

from reasoning_models_infrastructure.analysis.cot_parser import analyze_reasoning_trace
from reasoning_models_infrastructure.dataset.scenarios import (
    Difficulty,
    ScenarioCategory,
    filter_scenarios,
    load_scenarios,
)
from reasoning_models_infrastructure.evaluation.metrics import evaluate_response
from reasoning_models_infrastructure.evaluation.scorer import (
    aggregate_results,
    compare_models,
)
from reasoning_models_infrastructure.models.mock_models import (
    MockReasoningModel,
    MockSmallReasoningModel,
    MockStandardModel,
)


def _get_models() -> list[Any]:
    """Instantiate all mock models for evaluation."""
    return [
        MockStandardModel(),
        MockReasoningModel(),
        MockSmallReasoningModel(),
    ]


@click.group()
@click.version_option(version="0.1.0", prog_name="reason-eval")
def cli() -> None:
    """Evaluate reasoning models on infrastructure troubleshooting tasks."""


@cli.command()
@click.option(
    "--scenarios-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to scenarios JSON file. Defaults to bundled fixture.",
)
@click.option(
    "--category",
    type=click.Choice([c.value for c in ScenarioCategory]),
    default=None,
    help="Filter to a specific scenario category.",
)
@click.option(
    "--difficulty",
    type=click.Choice([d.value for d in Difficulty]),
    default=None,
    help="Filter to a specific difficulty level.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output file for evaluation results JSON.",
)
def run(
    scenarios_file: Path | None,
    category: str | None,
    difficulty: str | None,
    output: Path | None,
) -> None:
    """Run evaluation of mock models against scenario dataset."""
    scenarios = load_scenarios(scenarios_file)

    cat_filter = ScenarioCategory(category) if category else None
    diff_filter = Difficulty(difficulty) if difficulty else None
    scenarios = filter_scenarios(scenarios, category=cat_filter, difficulty=diff_filter)

    if not scenarios:
        click.echo("No scenarios matched the filter criteria.", err=True)
        sys.exit(1)

    click.echo(f"Evaluating {len(scenarios)} scenarios across 3 models...")

    models = _get_models()
    all_results: dict[str, list[dict[str, Any]]] = {}

    for model in models:
        model_results = []
        for scenario in scenarios:
            prompt = scenario.to_prompt()
            response = model.evaluate(prompt, scenario.scenario_id)
            result = evaluate_response(response, scenario)
            model_results.append(result.to_dict())

        all_results[model.model_name] = model_results
        click.echo(f"  {model.model_name}: {len(model_results)} scenarios evaluated")

    report = {"evaluation_results": all_results, "num_scenarios": len(scenarios)}

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(report, f, indent=2)
        click.echo(f"Results written to {output}")
    else:
        click.echo(json.dumps(report, indent=2))


@cli.command()
@click.option(
    "--scenarios-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to scenarios JSON file.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output file for analysis results JSON.",
)
def analyze(scenarios_file: Path | None, output: Path | None) -> None:
    """Analyze chain-of-thought reasoning traces from reasoning models."""
    scenarios = load_scenarios(scenarios_file)
    reasoning_models = [MockReasoningModel(), MockSmallReasoningModel()]

    click.echo(f"Analyzing reasoning traces for {len(scenarios)} scenarios...")

    analyses: dict[str, list[dict[str, Any]]] = {}

    for model in reasoning_models:
        model_analyses = []
        for scenario in scenarios:
            prompt = scenario.to_prompt()
            response = model.evaluate(prompt, scenario.scenario_id)
            analysis = analyze_reasoning_trace(response)
            model_analyses.append(analysis.to_dict())

        analyses[model.model_name] = model_analyses
        total_steps = sum(a["total_steps"] for a in model_analyses)
        click.echo(f"  {model.model_name}: {total_steps} total reasoning steps")

    report = {"reasoning_analyses": analyses, "num_scenarios": len(scenarios)}

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(report, f, indent=2)
        click.echo(f"Analysis written to {output}")
    else:
        click.echo(json.dumps(report, indent=2))


@cli.command()
@click.option(
    "--scenarios-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to scenarios JSON file.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output file for comparison report JSON.",
)
def report(scenarios_file: Path | None, output: Path | None) -> None:
    """Generate comparison report across all models."""
    scenarios = load_scenarios(scenarios_file)
    models = _get_models()

    click.echo(f"Generating comparison report for {len(scenarios)} scenarios...")

    difficulty_map = {s.scenario_id: s.difficulty for s in scenarios}
    model_aggregates = {}

    for model in models:
        results = []
        for scenario in scenarios:
            prompt = scenario.to_prompt()
            response = model.evaluate(prompt, scenario.scenario_id)
            result = evaluate_response(response, scenario)
            results.append(result)

        agg = aggregate_results(results, difficulty_map)
        model_aggregates[model.model_name] = agg

    comparison = compare_models(model_aggregates)

    full_report = {
        "comparison": comparison,
        "model_details": {
            name: agg.to_dict() for name, agg in model_aggregates.items()
        },
        "num_scenarios": len(scenarios),
    }

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(full_report, f, indent=2)
        click.echo(f"Report written to {output}")
    else:
        click.echo(json.dumps(full_report, indent=2))

    click.echo("\n--- Model Rankings ---")
    for entry in comparison["rankings"]:
        rank = entry["rank"]
        name = entry["model_name"]
        score = entry["mean_overall"]
        delta = entry.get("delta_from_best", 0)
        delta_str = f" (-{delta:.4f})" if delta > 0 else ""
        click.echo(f"  #{rank} {name}: {score:.4f}{delta_str}")
