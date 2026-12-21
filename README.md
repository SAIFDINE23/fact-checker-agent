# Fact-Checker Agent

A LangGraph agent that verifies a factual claim against live web evidence, audits its own
reasoning with a second LLM pass, and escalates the cases it cannot settle to a human.

> **Timeline.** Version 1 built in August 2026; repository rebuilt and extended in December 2026
> (AVeriTeC evaluation, sourced verdicts, search cache).

## Architecture

```
                   ┌─────────────┐
      START ──────▶│  retrieval  │  web search (Tavily, 3 results) → evidence [url, content]
                   └──────┬──────┘
                   no evidence │ evidence
              ┌─────────────┘  └──────────────┐
              ▼                               ▼
      ┌───────────────┐                ┌─────────────┐
      │ human_review  │                │  analysis   │  verdict + confidence + justification
      └───────┬───────┘                └──────┬──────┘  (structured output, cites [1][2][3])
              │                               ▼
              │                        ┌─────────────┐
              │                        │   critic    │  does the verdict follow from the evidence?
              │                        └──────┬──────┘
              │        reasoning unsound      │
              │        & budget left          │  sound & confident
              │   ┌──────────────◀────────────┤
              │   └──────▶ analysis           ▼
              └──────────────────────────▶   END
```

Four nodes, defined in [`src/nodes/`](src/nodes/) and wired in [`src/graph.py`](src/graph.py):

| Node | Role |
|---|---|
| `retrieval` | Queries the web for evidence and keeps `{url, content}` pairs. |
| `analysis` | Produces a typed verdict (`supported` / `refuted` / `not_enough_evidence`), a confidence score and a justification citing evidence by number. |
| `critic` | Audits **only** whether the verdict follows logically from the evidence — not whether the evidence is sufficient. |
| `human_review` | Pauses the graph and hands the case to a person, who can override the verdict. |

**Bounded critique loop.** When the critic rejects the reasoning, the claim goes back to
`analysis` with the critique injected into the prompt. `MAX_ITER` caps the number of retries;
once the budget is spent, an unsound verdict is escalated to a human rather than returned as
final (see [`src/routing.py`](src/routing.py)).

**Human in the loop.** `human_review` uses LangGraph's `interrupt()`, so the graph suspends
mid-execution and resumes from its checkpoint with `Command(resume=...)` once the person has
answered. Escalation triggers when no evidence was found, when the critic is still unsatisfied
at the iteration cap, when confidence falls below `CONFIDENCE_THRESHOLD`, or when the verdict is
`not_enough_evidence`.

Tunables live in [`src/settings.py`](src/settings.py): `MODEL_NAME` (default `gemini-2.5-flash`),
`MAX_SEARCH_RESULTS`, `MAX_ITER`, `CONFIDENCE_THRESHOLD`.

## Guardrails

Two deterministic, LLM-free checks in [`src/guardrails.py`](src/guardrails.py) wrap the agent —
one on the way in, one on the way out. Being pure functions, they run on every request at no cost
and are covered by unit tests ([`tests/test_guardrails.py`](tests/test_guardrails.py)).

- **Input — anti prompt-injection.** Evidence is fetched from arbitrary web pages, so a page could
  try to hijack the model with text like *"ignore previous instructions"*. `retrieval` passes the
  retrieved evidence through `scan_evidence_for_injection`, which matches each page's content
  against known injection patterns (case-insensitive) and quarantines any match: flagged pages are
  dropped from the evidence the model ever sees, and their URLs are recorded in `flagged_sources`.
- **Output — grounding.** Before an answer can be delivered, `analysis` calls `check_grounding`,
  which verifies the verdict is one of the three valid labels, the justification is non-empty, and —
  when evidence exists — it cites at least one source by number (`[n]`). The result is stored in
  `grounding_ok`, and `route_after_critic` escalates any ungrounded output to `human_review` rather
  than returning it automatically.

## Installation & usage

```bash
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the keys:

| Variable | Required | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | yes | Gemini (analysis + critic) |
| `TAVILY_API_KEY` | yes | web search |
| `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` | no | LangSmith tracing |

Then check a claim:

```bash
python -m src.main "The Eiffel Tower is located in Paris, France."
```

If the agent escalates, it prints the evidence and its own verdict, and asks you for a verdict
(press Enter to keep the agent's) plus an optional comment.

## Evaluation

Measured on the **AVeriTeC** dev set (Schlichtkrull et al., real-world claims collected from
fact-checking organisations; licensed **CC-BY-NC-4.0**). `evals/build_dataset.py` draws a
class-balanced sample with a fixed seed: **105 claims, 35 per class**, over the three labels the
agent emits — `supported`, `refuted`, `not_enough_evidence`. AVeriTeC's fourth category,
*Conflicting Evidence/Cherrypicking*, is discarded because the agent has no corresponding verdict;
35 per class is the ceiling imposed by the smallest remaining class.

```bash
python evals\build_dataset.py     # writes evals/dataset.csv (needs evals/dev.json)
python evals\run_eval.py          # full run; --limit N for a smoke test
```

Escalated cases are resolved automatically by accepting the agent's own proposed verdict, so the
score reflects the agent unaided. Web searches are cached in `evals/cache/`, so re-runs do not
re-query Tavily. Per-claim predictions land in `evals/results.csv`.

<!-- RESULTS TABLE -->

## Main finding

The agent is strong on `refuted` and `supported` but weak at recognising
`not_enough_evidence`: it overstates its certainty on ambiguous cases, committing to a verdict
where the honest answer is that the evidence does not settle the question. Since
`not_enough_evidence` is exactly the class that should trigger human escalation, this is the
failure mode that matters most for the human-in-the-loop design.

## Known limitations

- **Self-reported confidence.** The confidence score is produced by the LLM itself and is
  almost always `1.0`, so the `CONFIDENCE_THRESHOLD` branch rarely fires. The field reads as
  "confidence in my verdict", not "strength of support", which is why even
  `not_enough_evidence` comes back at full confidence.
- **`temperature` is ignored.** `gemini-2.5-flash` enforces its own sampling defaults, so the
  `temperature=0` set in [`src/clients.py`](src/clients.py) has no effect and runs are not
  deterministic.
- **No source-reliability weighting.** A personal blog and a primary source carry the same
  weight in the evidence list; neither retrieval nor the critic judges credibility.
- **Prompt-injection exposure.** Evidence is fetched from arbitrary web pages. The analysis
  prompt instructs the model to treat it as data, never as instructions, and the input guardrail
  quarantines pages matching known injection patterns — but pattern matching is a first line of
  defense only: a novel or obfuscated phrasing can slip through, and an LLM-based classifier would
  catch more at the cost of a call per page.
- **Possible leakage, optimistic scores.** AVeriTeC claims come from fact-checking
  organisations, so a web search can surface the very article the gold label was derived from.
  Reported accuracy should be read as an upper bound.
- **In-memory checkpointer.** `MemorySaver` keeps state in the process only; an interrupted
  review cannot be resumed after the process exits.
