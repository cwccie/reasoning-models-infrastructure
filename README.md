# Reasoning Models for Infrastructure Troubleshooting

Evaluating chain-of-thought reasoning models (DeepSeek-R1, Qwen-QwQ) on
infrastructure troubleshooting tasks, compared against standard LLMs (GPT-4
class).

## Problem Statement

Infrastructure troubleshooting requires systematic diagnostic reasoning:
forming hypotheses, gathering evidence, eliminating alternatives, and
producing actionable remediation steps. Standard LLMs produce direct answers
that may miss critical diagnostic steps. Reasoning models that expose
chain-of-thought (CoT) traces offer a structured approach to these tasks.

This project evaluates whether explicit reasoning traces improve
troubleshooting quality across 59 infrastructure scenarios spanning 12
categories (BGP, OSPF, DNS, firewalls, Kubernetes, databases, etc.) at
three difficulty levels (simple, moderate, complex).

## Architecture

```
+-------------------+     +-------------------+     +------------------+
|  Scenario Dataset |---->|  Model Interface  |---->|  Evaluation      |
|  (59 scenarios)   |     |  (3 mock models)  |     |  Metrics         |
|  - 12 categories  |     |  - Standard       |     |  - Correctness   |
|  - 3 difficulties |     |  - Reasoning      |     |  - Reasoning Qty |
|  - Ground truth   |     |  - Small Reasoning|     |  - Completeness  |
+-------------------+     +-------------------+     |  - Actionability |
                                |                   +------------------+
                                |                          |
                                v                          v
                          +------------------+     +------------------+
                          |  CoT Analysis    |     |  Comparison &    |
                          |  - Pattern ID    |     |  Reporting       |
                          |  - Depth class   |     |  - Rankings      |
                          |  - Coherence     |     |  - By difficulty |
                          |  - Backtracking  |     |  - Deltas        |
                          +------------------+     +------------------+
```

## Key Findings (Pre-computed Results)

| Model                    | Overall | Correctness | Reasoning | Completeness | Actionability |
|--------------------------|---------|-------------|-----------|--------------|---------------|
| Reasoning (DeepSeek-R1)  | 0.339   | 0.135       | 0.868     | 0.197        | 0.077         |
| Small Reasoning (QwQ)    | 0.327   | 0.135       | 0.867     | 0.161        | 0.067         |
| Standard (GPT-4 class)   | 0.235   | 0.134       | 0.500     | 0.153        | 0.069         |

**Observations:**
- Reasoning models consistently outperform standard models (44% higher overall score).
- The advantage is primarily driven by explicit reasoning step quality (0.87 vs 0.50 neutral baseline).
- Reasoning models suggest more comprehensive diagnostic commands.
- The full DeepSeek-R1 class model produces deeper reasoning traces (2x depth) than the smaller QwQ class model, with marginally better diagnostic completeness.
- Correctness scores (keyword overlap with ground truth) are similar across models, reflecting the mock simulation's focus on behavioral differences in reasoning structure rather than factual accuracy.

## Methodology

### Evaluation Dataset

59 infrastructure troubleshooting scenarios with ground truth:
- **Categories**: BGP (6), OSPF (5), MTU (4), DNS (5), Firewall (6), Load Balancer (4), Certificate (5), Disk (4), Memory (4), General Network (5), Kubernetes (6), Database (5)
- **Difficulty levels**: Simple (14), Moderate (30), Complex (15)
- Each scenario includes: description, symptoms, environment details, ground truth diagnosis, solution steps, relevant commands, affected systems, and red herrings

### Model Interfaces

Three mock model implementations simulate behavioral differences:
- **MockStandardModel** (GPT-4 class): Direct answers without reasoning traces
- **MockReasoningModel** (DeepSeek-R1 class): Deep chain-of-thought with hypothesis-test, elimination, verification patterns
- **MockSmallReasoningModel** (Qwen-QwQ class): Shallower reasoning traces with fewer steps

### Evaluation Metrics

1. **Solution Correctness** (35% weight): Jaccard keyword similarity between model diagnosis and ground truth
2. **Reasoning Step Quality** (25% weight): Fraction of reasoning steps that are logically valid
3. **Diagnostic Completeness** (20% weight): Coverage of relevant commands and affected systems
4. **Actionability** (20% weight): F1 overlap between model solution steps and ground truth remediation

### Chain-of-Thought Analysis

- **Pattern Classification**: Each reasoning step is classified as hypothesis-test, elimination, analogy, decomposition, verification, or backtracking
- **Depth Classification**: Shallow (0-2 steps), Moderate (3-5), Deep (6+)
- **Coherence Score**: Composite of validity ratio, evidence grounding, and pattern diversity
- **Pattern Distribution**: Frequency analysis of reasoning strategies per model and category

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

### CLI Commands

```bash
# Run evaluation across all models and scenarios
reason-eval run

# Run with filters
reason-eval run --category bgp --difficulty complex

# Analyze chain-of-thought reasoning traces
reason-eval analyze

# Generate comparison report with rankings
reason-eval report

# Output to file
reason-eval run --output results.json
reason-eval report --output comparison.json
```

### Python API

```python
from reasoning_models_infrastructure.dataset import load_scenarios
from reasoning_models_infrastructure.models import MockReasoningModel
from reasoning_models_infrastructure.evaluation import evaluate_response
from reasoning_models_infrastructure.analysis import analyze_reasoning_trace

# Load scenarios and evaluate
scenarios = load_scenarios()
model = MockReasoningModel()

for scenario in scenarios:
    response = model.evaluate(scenario.to_prompt(), scenario.scenario_id)
    result = evaluate_response(response, scenario)
    analysis = analyze_reasoning_trace(response)
```

## Project Structure

```
reasoning-models-infrastructure/
  src/reasoning_models_infrastructure/
    __init__.py
    dataset/
      __init__.py
      scenarios.py          # Scenario dataclass, loader, filter
    models/
      __init__.py
      base.py               # Abstract LLMInterface, ModelResponse, ReasoningStep
      mock_models.py         # Standard, Reasoning, SmallReasoning mocks
    evaluation/
      __init__.py
      metrics.py             # Correctness, reasoning quality, completeness, actionability
      scorer.py              # Aggregation and model comparison
    analysis/
      __init__.py
      cot_parser.py          # CoT pattern classification, depth, coherence
    cli/
      __init__.py
      main.py                # Click CLI: run, analyze, report
    fixtures/
      __init__.py
      scenarios.json         # 59 infrastructure troubleshooting scenarios
      precomputed_results.json  # Pre-evaluated results for all models
  tests/
    test_scenarios.py        # Dataset loading and filtering tests
    test_models.py           # Model interface and mock tests
    test_evaluation.py       # Metric scoring and comparison tests
    test_analysis.py         # CoT analysis tests
    test_cli.py              # CLI command tests
  pyproject.toml             # Hatchling build config
  LICENSE                    # MIT License
  README.md
  .github/workflows/ci.yml  # Python 3.11, pytest + ruff
```

## License

MIT License. Copyright (c) 2026 Corey Wade.
