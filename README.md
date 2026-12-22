# LabelLens

**Evaluating Tool Use and Evidence-Grounded Reasoning in an LLM Agent**

LabelLens is a research prototype for studying how reliably large language model agents choose and use external tools. The system uses packaged-food questions as a controlled environment for evaluating tool selection, evidence collection, parameter use, dependency ordering, and abstention.

This repository contains the implementation, frozen evidence snapshots, benchmarks, evaluation code, and experimental artifacts developed for a Fall 2026 Special Studies project at Smith College.

## Research Questions

This project investigates two primary questions:

1. **How reliably can an LLM agent choose appropriate tools, collect sufficient evidence, and recognize when it should answer a user's query versus abstain?**

2. **Can tool-use behavior be improved by comparing successful and unsuccessful trajectories and using those comparisons to update the Actor's instructions?**

The project is motivated by the observation that final-answer correctness alone may hide important failures in an agent's tool-use process. An agent can choose the correct tool but use incorrect parameters, retrieve incomplete evidence, or reach the correct answer through an unreliable trajectory.

LabelLens therefore evaluates both the final outcome and the trajectory that produced it.

---

## System Overview

LabelLens is a tool-using LLM agent designed to answer evidence-based questions about packaged food products.

Given a user question, the system:

1. identifies the product being discussed;
2. determines what external evidence is needed;
3. selects and calls the appropriate tool or tools;
4. observes the returned evidence;
5. continues collecting information when necessary; and
6. either answers the question or abstains when the available evidence is insufficient.

At a high level:

```text
User Query
    ↓
Actor
    ↓
Action
    ↓
Orchestrator
    ↓
Tool
    ↓
Observation
    ↓
State Update
    ↓
Actor
```

This loop continues until the Actor selects either `finish` or `abstain`.

### Actor

The **Actor** is the language-model component responsible for deciding what to do next. At each step, it receives the current observable state and selects exactly one next action.

The Actor does not execute tools directly.

### Orchestrator

The **Orchestrator** executes the action selected by the Actor. It validates the requested action, executes the appropriate tool, returns the resulting observation, updates the observable state, and records the trajectory.

This separation makes the Actor's decision-making process observable without giving the Orchestrator responsibility for deciding which tool should be used.

---

## Available Actions

| Action | Purpose |
|---|---|
| `identify_product` | Resolves the product referenced in the user's question. |
| `get_ingredient_evidence` | Retrieves ingredient and allergen evidence. |
| `get_certification_evidence` | Retrieves available certification evidence. |
| `get_recall_evidence` | Retrieves recall evidence using relevant recall parameters such as UPC, lot, batch, package type, or status. |
| `finish` | Produces an evidence-grounded final answer and ends the trajectory. |
| `abstain` | Ends the trajectory when the available evidence is insufficient to support a reliable answer. |

Product-specific evidence tools depend on successful product identification.

For example:

```text
identify_product
    ↓
get_recall_evidence
    ↓
finish
```

---

## Evidence and Data

The formal experiments use a **frozen, versioned evidence snapshot** containing evidence for real packaged-food products.

Freezing the evidence ensures that every experimental condition sees the same information even if external websites, APIs, or product information later change.

The repository also contains synthetic fixtures used for automated unit testing. These fixtures are separate from the real-product evidence used in the formal experiments.

### Evidence Status

The formal benchmark uses three evidence states:

- `SUPPORTED`
- `NOT_SUPPORTED`
- `UNKNOWN`

`UNKNOWN` represents insufficient evidence and is intentionally distinct from `NOT_SUPPORTED`.

This distinction is important for evaluating abstention. Missing evidence should not automatically be interpreted as evidence that a claim is false.

---

## Trajectory Logging

Each LabelLens run records the complete observable trajectory, including:

- Actor decisions;
- selected tool names;
- tool arguments;
- tool observations;
- collected evidence;
- state updates; and
- the final `finish` or `abstain` decision.

The project evaluates observable behavior only. Hidden chain-of-thought reasoning is neither recorded nor evaluated.

These trajectories make it possible to distinguish final-answer correctness from the quality of the tool-use process that produced the answer.

---

## Evaluation Metrics

LabelLens evaluates several dimensions of tool-use reliability.

### Required-Tool Recall

Whether every tool required by the benchmark case appeared in the trajectory.

### Evidence Coverage

Whether all evidence types required by the benchmark case were collected.

Evidence coverage is evaluated separately from parameter correctness. A trajectory may retrieve the expected category of evidence while still using insufficiently precise tool arguments.

### Product Identification Correctness

Whether the Actor correctly identified the product mentioned in the question.

### Parameter Correctness

Whether required tool arguments, such as UPC, lot number, batch number, package type, or status, were supplied correctly.

### Dependency / Order Correctness

Whether tool calls with genuine dependencies occurred in the required order.

### Unnecessary and Repeated Calls

Whether the Actor called tools that were not needed or repeated equivalent calls without gaining useful new information.

### Answer-vs.-Abstain Correctness

Whether the Actor correctly determined that the available evidence was sufficient to answer or that it should instead abstain.

### Final-Answer Correctness

When the Actor chooses to answer, the resulting free-text answer is reviewed separately for semantic correctness.

This distinction allows LabelLens to identify cases in which the Actor correctly decides that it has enough evidence to answer but nevertheless produces an incorrect answer.

---

# Experiments

The project progressed through three evaluation stages:

1. a baseline reliability experiment;
2. an AvaTaR-inspired optimization experiment on a held-out benchmark; and
3. a post-hoc parameter-sensitive stress test.

The stress test was introduced only after the held-out experiment revealed a ceiling effect. It should therefore be interpreted as a post-hoc extension rather than as a third preplanned experiment.

---

## Experiment 1: Baseline Reliability

The first formal experiment evaluated the Actor on a frozen 10-case benchmark.

The benchmark included:

- certification questions;
- ingredient and allergen questions;
- a compound question requiring multiple evidence sources;
- an insufficient-evidence case requiring abstention; and
- six recall questions involving parameter-sensitive lookup behavior.

### Baseline Results

| Metric | Result |
|---|---:|
| Required-tool recall | 100% |
| Evidence coverage | 100% |
| Product identification correctness | 100% |
| Dependency/order correctness | 100% |
| Answer-vs.-abstain correctness | 100% |
| Recall-parameter correctness | 66.7% (4/6) |
| Unnecessary tool calls | 0 |
| Repeated tool calls | 0 |
| Final-answer correctness | 90% (9/10) |

The primary weakness appeared in recall-tool parameter use.

One case demonstrated that a trajectory can contain a parameter error while still producing the correct final answer. Another parameter error resulted in an incorrect final answer.

This motivated the project's central evaluation principle:

> Choosing the right tool does not necessarily mean using the tool correctly.

---

## Experiment 2: AvaTaR-Inspired Optimization

The second experiment investigated whether trajectory comparison could improve parameter-use behavior.

The procedure was inspired by **AvaTaR: Optimizing LLM Agents for Tool Usage via Contrastive Reasoning**.

Baseline recall trajectories were provided to a Comparator. The Comparator received information about:

- ordered tool calls;
- actual tool arguments;
- required recall parameters; and
- parameter-correctness outcomes.

It did not receive raw evidence payloads or source URLs.

The Comparator identified a general pattern: successful calls supplied the parameters necessary to distinguish the relevant record, while unsuccessful calls omitted or weakened required qualifiers.

It generated the following guidance:

> Before making a tool call, identify all parameters that could affect the answer and pass each one explicitly and precisely. Do not assume that a partial identifier or a broader description is sufficient.

This guidance was appended verbatim to the frozen baseline Actor instructions. No product-specific rules were manually added.

### Held-Out Evaluation

A new eight-case benchmark was created and frozen before evaluation.

The baseline and optimized Actors were evaluated on the same cases with three independent repetitions per case:

```text
8 cases × 2 Actor conditions × 3 repetitions = 48 executions
```

The Experiment 2 cases were held out from the Comparator: the Comparator generated its guidance from Experiment 1 trajectories and did not see these new cases before evaluation.

### Results

Both conditions achieved 100% on all reported scored metrics.

Recall-parameter correctness was:

```text
Baseline:  12/12
Optimized: 12/12
```

Both Actors also produced semantically correct final answers in all 24 executions per condition.

The result therefore produced a **ceiling effect**. Because the baseline Actor was already perfect on the held-out benchmark, there was no measurable room for the optimized condition to score higher.

This experiment consequently provides no measurable evidence of either improvement or regression from the Comparator-derived guidance.

---

## Post-Hoc Parameter-Sensitive Stress Test

Because Experiment 2 reached ceiling performance, a separate stress test was designed after observing those results.

The goal was to determine whether more difficult cases could expose parameter-use failures that the held-out benchmark did not discriminate.

Although the decision to conduct the stress test was post hoc, the following were defined and frozen before either Actor condition was evaluated:

- benchmark cases;
- expected outcomes;
- required parameters;
- forbidden parameters; and
- scoring criteria.

The benchmark contained:

- six parameter-sensitive stress cases; and
- six regression controls.

Each case was evaluated three times under both Actor conditions:

```text
12 cases × 2 Actor conditions × 3 repetitions = 72 executions
```

### Parameter-Set Correctness

The stress test introduced an additional metric called **parameter-set correctness**.

The existing recall-parameter metric checks whether required parameter names and values are present.

Parameter-set correctness additionally checks whether the Actor avoids case-specific parameters that should not be supplied.

This distinction matters because an extra parameter can alter the behavior of a deterministic tool even when every required parameter is present.

### Stress-Test Results

| Metric | Baseline | Optimized |
|---|---:|---:|
| Recall-parameter correctness | 18/21 (85.7%) | 18/21 (85.7%) |
| Parameter-set correctness | 15/21 (71.4%) | 15/21 (71.4%) |
| Manual semantic correctness | 34/36 (94.4%) | 36/36 (100%) |

The harder benchmark successfully broke the ceiling observed in Experiment 2.

However, the two Actor conditions showed the same structural parameter performance. The semantic difference arose from exact string matching within one unstable case rather than from a consistent difference in parameter-selection behavior.

The stress test therefore found **no measurable structural improvement from the Comparator-derived guidance**.

---

## Main Findings

Across the experiments, LabelLens demonstrates that final-answer correctness alone is not sufficient for evaluating tool-using agents.

Several important patterns emerged:

- The Actor could select all required tools while still using incorrect parameters.
- A parameter-level error could be hidden by a correct final answer.
- Correct evidence coverage did not guarantee correct parameterization.
- Deterministic tool behavior could mask an incorrect trajectory.
- A benchmark that is too easy can create a ceiling effect that prevents an intervention from being meaningfully compared with a baseline.
- Making the benchmark more parameter-sensitive exposed systematic failures that were invisible in the easier held-out evaluation.
- The Comparator successfully identified parameter precision as a weakness, but its general textual guidance did not measurably correct the more specific structural failures exposed by the stress test.

The results therefore support **trajectory-level evaluation** as an important complement to final-answer evaluation for tool-using agents.

---

## Repository Structure

The repository is organized around the LabelLens agent, evidence tools, benchmark data, trajectory logging, and experimental evaluation.

```text
LabelLens/
├── src/
│   └── labellens/
│       ├── agent/
│       │   ├── decision.py
│       │   ├── llm_client.py
│       │   ├── react_actor.py
│       │   ├── react_orchestrator.py
│       │   └── state.py
│       ├── evidence/
│       ├── evaluation/
│       ├── tools/
│       └── trajectory/
├── data/
│   ├── fixtures/
│   ├── snapshots/
│   └── experiments/
├── tests/
├── docs/
└── README.md
```

Additional experiment-specific files in the repository contain the frozen benchmarks, Comparator artifacts, saved results, and analysis used for the formal experiments.

---

# Reproducing the Project

## Requirements

LabelLens requires Python 3.11 or later.

Clone the repository:

```bash
git clone https://github.com/meronoumer/LabelLens.git
cd LabelLens
```

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
pip install -e ".[dev]"
```

---

## Running the Test Suite

Run:

```bash
pytest
```

The automated test suite uses mock model behavior or directly exercises the tools and scoring infrastructure. It therefore does not require an OpenAI API key for the standard unit tests.

---

## Running LabelLens

### Deterministic Baseline Demo

```bash
python -m labellens.demo
```

### ReAct Multi-Tool Demo

```bash
python -m labellens.demo_react
```

This runs scripted scenarios through the Actor/Orchestrator architecture without requiring a live API call.

### Live LLM Actor

To run LabelLens with the live language-model Actor:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
python -m labellens.demo_react_live
```

A specific question can also be supplied directly:

```bash
python -m labellens.demo_react_live \
  "Is Original Cheerios kosher?"
```

To use the frozen research evidence snapshot:

```bash
python -m labellens.demo_react_live \
  --data-backend benchmark_v1 \
  "Is Original Cheerios kosher?"
```

Live runs require valid API access and may incur API usage costs.

---

## Reproducibility Notes

The formal experiments were designed to separate changes in Actor behavior from changes in external data or system implementation.

Where applicable:

- evidence snapshots were frozen;
- benchmark cases and expected outcomes were defined before evaluation;
- Actor conditions were compared against the same evidence;
- the Orchestrator and tool implementations were held fixed between experimental conditions;
- the baseline and optimized conditions differed through the Comparator-derived instruction addition;
- observable trajectories were saved for later inspection;
- automated trajectory metrics and manual semantic answer review were kept separate; and
- the post-hoc stress benchmark was frozen before either Actor condition was evaluated on it.

The Experiment 2 benchmark was held out from the Comparator used to generate the optimized instructions.

The Experiment 3 stress test was designed after observing Experiment 2's ceiling effect and is therefore explicitly reported as post hoc.

---

## Research Scope and Limitations

LabelLens is a controlled research prototype, not a production food-safety, medical, or dietary-advice system.

The experiments use relatively small benchmarks and intentionally emphasize recall questions because the recall interface provides the richest parameter-sensitive behavior in the current system.

The evidence environment is frozen rather than retrieved live. This improves experimental control but does not evaluate failures caused by changing external sources.

The recall tool also evaluates optional parameters according to deterministic tool logic rather than providing a general model of arbitrary real-world APIs.

The current optimization experiment evaluates one Comparator-generated textual instruction update. The null structural result should therefore not be interpreted as evidence that trajectory-derived optimization in general cannot improve tool-using agents.

---

## Future Work

Possible extensions include:

- evaluating richer schema-aware Actor guidance;
- distinguishing required, irrelevant, and potentially interfering parameters explicitly;
- expanding the benchmark across more products and evidence types;
- evaluating additional models and prompting strategies;
- expanding conflict-detection cases;
- testing live or changing evidence environments;
- evaluating more complex multi-tool dependencies; and
- developing LabelLens into an educational module for teaching trajectory-level evaluation of tool-using LLM agents.

Any future intervention informed by the current stress-test results should be evaluated on a new held-out benchmark rather than tuned and re-evaluated on the existing stress cases.

---

## References

The project was primarily informed by:

- Yao et al. (2023), **ReAct: Synergizing Reasoning and Acting in Language Models**
- Schick et al. (2023), **Toolformer: Language Models Can Teach Themselves to Use Tools**
- Wu et al. (2024), **AvaTaR: Optimizing LLM Agents for Tool Usage via Contrastive Reasoning**
- He et al. (2025), **TRAJECT-Bench: A Trajectory-Aware Benchmark for Evaluating Agentic Tool Use**

See the final project report for the complete discussion of related work and experimental methodology.

---

## Author

**Meron Oumer**  
Smith College  
B.A. Computer Science & Applied Mathematics  
Special Studies: LLM Agents and Tool Use  
Fall 2026
