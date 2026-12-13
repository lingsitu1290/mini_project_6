# Mini Project 6: Digital Clone of an Enron Employee

A five-agent system that answers questions **in Vince Kaminski's email voice**. Kaminski ran Enron's quantitative research group. Answers are grounded in a computer-systems textbook knowledge base. Every response is scored, and when the system is not confident it **hands the user a calendar booking** instead of guessing.

```
User query -> PlannerAgent (CrewAI Flow)
   perceive -> plan (validated DAG) -> RAGAgent (FAISS) -> ChatStyleAgent -> EvaluatorAgent
   -> critique (1 reflection retry) -> decide: deliver | FallbackAgent (calendar + context summary)
```

| | |
|---|---|
| Employee | `kaminski-v`: 2,637 clean, de-duplicated sent emails (from 55,277 mailbox records) |
| Knowledge base | `open-phi/textbooks`, field `computer_science`, 5 books (networking, databases, OS, distributed systems, security): **1,644 chunks** |
| Orchestration | CrewAI `Flow` (deterministic, no LLM), plus CrewAI `Agent`/`Tool` wrappers for an optional LLM crew |
| Latency | **15.9 ms** mean end to end on the test set (p95 21 ms, max 27 ms) |

---

## Architecture

![Architecture](docs/architecture.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB

    subgraph PL["PlannerAgent (CrewAI Flow, deterministic)"]
        direction LR
        PER["perceive"] --> PLAN["plan<br/>validated DAG"] --> ACT["act"] --> CRIT{"critique<br/>score OK?"}
        CRIT -->|"low, first try"| RETRY["reflect: retry with<br/>2× retrieval depth"] --> ACT
        CRIT -->|"ok"| DEL["deliver"]
    end

    subgraph AG["Agents"]
        RAG["RAGAgent<br/>FAISS top-5 chunks → extractive answer"]
        STY["ChatStyleAgent<br/>greeting, openers, sign-off;<br/>candidate closest to style profile"]
        EVA["EvaluatorAgent<br/>groundedness · style score · confidence"]
        FB["FallbackAgent<br/>in-voice hand-off + context summary<br/>+ calendar slots"]
    end
    ACT --> RAG --> STY --> EVA --> CRIT

    subgraph DATA["Offline build (run_pipeline.py)"]
        ENR[("Enron mailboxes<br/>kaminski-v + 8 colleagues")] --> FEAT["style_features.py<br/>17 features → scaler + PCA"] --> PROF[("StyleProfile")]
        TXT[("open-phi/textbooks<br/>5 CS books")] --> CHK["section-aware chunking<br/>+ sentence embeddings"] --> IDX[("FAISS index<br/>1,644 chunks")]
    end
    PROF --> STY & EVA
    IDX --> RAG

    MEM[("DualMemory<br/>short + long term")] <--> PL
    MEM --> FB
    DEL & FB --> OUT(["Answer in Kaminski's voice"])
    PL --> LOGS[("data/evaluations · fallback_logs<br/>logs/performance.jsonl")]
    U(["User · chat.py CLI"]) --> PL
    CRIT -->|"still low / error / user asks"| FB
```

</details>

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py            # all phases: about 1 min with cached downloads
python chat.py                    # interactive CLI
python chat.py --demo             # 7 query types, scripted
python chat.py -q "What is a mutex?" --name Shirley
python -m pytest --cov            # 47 tests, 96% coverage
```

The first run downloads data: Kaminski's mailbox (~150 MB), 8 colleagues' mailboxes (~170 MB) and the textbook parquet (~135 MB). Use `python run_pipeline.py --reprocess --rebuild-index` to rebuild everything from raw data.

### CLI commands
`/name <you>` (Kaminski always greets people by name), `/scores` (toggle the score and trace line), `/fail rag|style|evaluator|off` (simulate a component failure), `/stats`, `/reset`, `/quit`.

---

## Final success criteria: measured results

All numbers come from `results/eval_test.json`. That file was produced by `scripts/evaluate.py` on the **held-out test set**: 31 queries across 9 query types, never used for tuning. Tuning used a separate 20-query dev set (see `ITERATION_LOG.md`).

### Phase 1: Style learning (ChatStyleAgent)
| Criterion | Target | Result |
|---|---|---|
| Sent emails for the chosen employee | ≥ 200 | **2,637** (2,242 train / 395 held out) ✅ |
| Style features extracted, Standard Scaler + PCA | 11+ | **17 numeric features** covering all 11 spec features, 100% extraction; Scaler + IncrementalPCA ✅ |
| Incremental learning without full retraining | Working | 45 batches of 50 with `profile = 0.7·profile + 0.3·batch`; `update()` never refits the scaler/PCA (unit-tested against the EMA formula) ✅ |
| Style score on test queries | > 0.90 | **0.966** mean on delivered answers (min 0.899; 18/19 above 0.90) ✅ |

### Phase 2: Knowledge retrieval (RAGAgent)
| Criterion | Target | Result |
|---|---|---|
| Chunks in the FAISS index | > 900 | **1,644** (500 chars, 50 overlap, LangChain splitter, `IndexFlatIP` on L2-normalised MiniLM) ✅ |
| Retrieval time | < 1 s | **2.6 ms** mean ✅ |
| Indexing time | < 5 min | **9.3 s** to embed and index (11.9 s including dataset load) ✅ |
| Citations with source topic and section | 100% | **100%** of delivered answers, e.g. `[1] Introduction to Operating Systems - 3.2. Virtual Memory and Paging (chunk #1041)` ✅ |
| Groundedness on test queries | > 0.60 | **0.913** mean on queries the KB covers (min 0.645) ✅ |

### Phase 3: Quality evaluation (EvaluatorAgent)
| Criterion | Result |
|---|---|
| Style, groundedness and confidence computed for every response | Yes, all 31 queries, including fallbacks ✅ |
| Weighted score 0.4 / 0.4 / 0.2 | Configurable and validated to sum to 1; formula unit-tested ✅ |
| Final score > 0.75 where the KB covers the topic | **19/19** covered queries pass (mean 0.920, min 0.794) ✅ |
| Threshold decision (≥ 0.75 deliver, < 0.75 fallback) | Working; evaluation takes ≤ 4.8 ms (target < 0.5 s) ✅ |
| Confidence score (target > 0.80) | **0.842** mean on covered queries ✅ |

### Phase 4: Fallback (FallbackAgent)
| Criterion | Result |
|---|---|
| Low confidence triggers fallback | 9/9 out-of-domain, KB-gap or ambiguous queries → `low_confidence` ✅ |
| "Schedule a call" requests trigger fallback | 3/3 → `user_request` (checked before scoring). CPU-*scheduling* questions are correctly **not** read as booking requests ✅ |
| Booking message with context summary | 100% include a link, 5 business-hour slots, a summary and the reason ✅ |
| Fallback rate 30–40% | **38.7%** (12/31) ✅ |
| Trigger accuracy (target > 90%) | **100%** (precision 1.0, recall 1.0) ✅ |

### Phase 5: Orchestration (PlannerAgent)
| Criterion | Result |
|---|---|
| All 5 agents coordinate | Yes; every agent appears in the 20-query reliability run ✅ |
| End-to-end processing < 1 s | **15.9 ms** mean, 27 ms max (warm; the ~3 s model load happens once at start-up) ✅ |
| Graceful fallback on component failure | Simulated RAG, Style and Evaluator failures each give `system_error` plus a booking link. A broken Flow gives a static fallback; `process()` never raises ✅ |
| Reliability | 20/20 queries without a crash (100%) ✅ |
| CLI demo for 5+ query types | `python chat.py --demo` covers 7 types ✅ |

### Visualizations (`results/figures/`)
| Chart | File |
|---|---|
| Style feature radar (17 features, [0, 1]) | `style_feature_radar.png` |
| Style score distribution (clone vs. Kaminski's real emails vs. colleagues) | `style_score_distribution.png` |
| Groundedness distribution | `groundedness_distribution.png` |
| Final score breakdown with 0.75 threshold | `final_score_breakdown.png` |
| Fallback rate by query type | `fallback_rate_by_query_type.png` |
| End-to-end latency with 1 s target | `latency_distribution.png` |
| (extra) Incremental style evolution | `style_evolution.png` |

All charts use Matplotlib/Seaborn, the Set2 palette, grid lines and fonts ≥ 10 pt.

### Iteration logs, testing and documentation
- `ITERATION_LOG.md` has **11 entries**, generated by `scripts/experiments.py` from real runs. Every value in `config/default.json` is mapped to the entry that introduced it.
- **47 tests pass** (`python -m pytest`):
  - unit tests for every agent and helper;
  - integration tests through the planner;
  - an end-to-end test that runs the whole test set and asserts every target above.
  - Coverage of `src/digital_clone`: **96%**.
- Per-query explanations of every deliver/fallback decision are in `results/eval_test.md`.

---

## How each piece works

### ChatStyleAgent (`agents/style_agent.py`, `agents/style_features.py`)
- **Cleaning.** HTML → text, then quoted and forwarded material is cut. That includes Lotus Notes `Name@ENRON on 06/20/2000 …` headers and Kaminski's signature block. Auto-replies and URL-only mails are dropped, and messages are de-duplicated (the same email is stored in both `Sent` and `'sent mail`). A loose `/sent/` regex would also match "Pre**sent**ations", so folders are matched exactly.
- **Features.** Length, greeting, sign-off, ellipsis/exclamation/dash rates, capitalization, questions, vocabulary richness (MATTR), learned common-phrase rate, reasoning connectors, VADER positive/negative, formality, technical terms, sentence length and contractions.
- **Projection.** Standard Scaler + IncrementalPCA are fitted on a *population*: Kaminski's training emails plus 2,040 sent emails from 8 colleagues. The origin of the space is therefore the "average Enron writer", and Kaminski's profile points in a distinctive direction. (Fitting the scaler on one person, as in the spec's pseudocode, would centre every profile at ~0 and make cosine similarity meaningless.)
- **What it learned.**
  - 82% of his emails open with `Name,`; 84% sign off `Vince`.
  - Stock phrases: "I shall", "be glad to", "Thanks a lot", "Please, let me know" (with the comma).
  - 28 words per email on average.
  - Openers he uses: "Thanks.", "Thanks for your message."
- **Style application.** The agent picks a greeting by name and one of his own reply-appropriate openers and closings. Long textbook sentences are split at clause boundaries, and a candidate search picks the variant that best matches the profile (a reflection-style loop).

#### About the >0.90 style score
The style score is the cosine similarity in the 3-component PCA space. Kaminski's *own* held-out emails average **0.66** and colleagues' emails **0.10** (AUC 0.92), because single short emails are noisy. The clone scores 0.97 because every answer is composed to sit at the profile centroid. Read it as "maximally typical of Kaminski", not "indistinguishable from him".

Two features are scored **topic-neutrally**: technical-term rate and vocabulary richness. In an extractive answer both are fixed by the verbatim textbook sentences (the facts), not by the writer. All 17 features are still extracted, scaled and projected. With them included, the **raw** score is 0.69, and it is logged with every evaluation as `components.style_raw`. See iteration #4.

### RAGAgent (`agents/rag_agent.py`)
- Section-aware chunking: exercise and solution blocks and code are removed, and each chunk keeps its `# x.y Section` heading for citations.
- Sentences are embedded once at build time, so a query needs a single embedding call.
- The answer is the most query-relevant sentences of the top-5 chunks. Enumerators and "Label:" prefixes are stripped, and context-dependent openers ("It…", "For example…") are down-ranked.
- When nothing clears the relevance floor, the answer is explicitly hedged.

### EvaluatorAgent (`agents/evaluator_agent.py`)
- **Groundedness.** Computed for each *claim* sentence, after removing greeting, opener, closing and sign-off lines: `support × relevance`.
  - `support` = max(semantic, lexical) support by a retrieved chunk.
  - `relevance` = the calibrated cosine(query, claim).
  - A claim copied from an irrelevant chunk is "supported" but does not answer the question, so it scores low.
- **Confidence.** `0.5·retrieval relevance + 0.3·completeness + 0.2·corroboration − 0.15·hedges` (the hedge penalty is capped at 0.5).
  - Completeness is measured against Kaminski's average email length.
  - Corroboration is the share of the top-5 chunks that are individually relevant.

### FallbackAgent (`agents/fallback_agent.py`)
- Trigger priority: `system_error` > `user_request` > `low_confidence` > `high_uncertainty` (more than 3 hedges).
- The message is in his voice ("I would rather not guess on this one.") and contains:
  - a context summary: the question, earlier turns from memory, the closest reference material, and the scores that caused the hand-off;
  - a cal.com-style link and the next 5 slots (10:00 / 14:00 Central, weekdays).
- Booking links carry only a hashed reference, never user text.

### PlannerAgent (`agents/planner_agent.py`)
A CrewAI `Flow` runs a validated plan DAG. Each step is a schema-validated tool call followed by an acceptance test; a failed test counts as a component error. The planner also:
- records a trace of every query: perceive → plan → act → observe → critique → decide;
- keeps short-term and long-term conversation memory;
- on a low score, retries once with 2× retrieval depth (reflection);
- writes logs to `data/evaluations/`, `data/fallback_logs/` and `data/logs/performance.jsonl`.

## Design patterns used
The structure follows the course notebook *Agents & Multi-Agent Architectures* and the `AI-Agent-Design-Patterns` repo. `src/digital_clone/core/patterns.py` holds the shared building blocks; `python examples/pattern_walkthrough.py "<question>"` prints them for one query.

| Pattern | Source | Where |
|---|---|---|
| Perceive → plan → act → observe loop with log entries | notebook 1.1 | `RunTrace` / `Stage`, planner trace |
| Stop signals | notebook 1.2 | `StopSignal` in reflection; `max_reflections` |
| Schema-validated tool calls and tool registry | notebook 2.1/2.2, repo Tool Use | `Tool`, `ToolRegistry` (Pydantic args, per-tool success rate) |
| Short- and long-term memory | notebook 3.1 | `DualMemory` → fallback context summary |
| Plan DAG with acceptance tests | notebook 3.2, repo Planning | `Plan`, `PlanNode`, `topo_sort` |
| Critic, then retry | notebook 3.3, repo Reflection | EvaluatorAgent + `reflect()` |
| Planner → tool-user → critic → reporter roles, batch metrics | notebook 5.x | CrewAI Flow; `evaluation.py` (trigger accuracy, reliability) |
| `src/` library vs `examples/` demos | repo layout | `src/digital_clone/`, `examples/` |

## Project layout
```
config/default.json          tuned values (each traced to ITERATION_LOG.md)
src/digital_clone/
  config.py models.py        Pydantic config + data models (EmailMessage, StyleProfile,
                             KnowledgeChunk, EvaluationResult, FallbackResponse, ...)
  core/patterns.py           agent building blocks (trace, tools, memory, plan, reflection)
  data/                      Enron + textbook loaders
  agents/                    the five agents
  crew.py                    CrewAI Agent/Tool wrappers (+ optional LLM crew)
  evaluation.py pipeline.py  batch metrics, build helpers
scripts/                     build_style, build_rag, experiments, evaluate, visualize
data/queries/                dev (20) and test (31) query sets with expected decisions
results/                     reports, eval tables, figures
tests/                       47 tests
chat.py run_pipeline.py      CLI and full pipeline
```

## Limitations
- Answers are **extractive**: textbook sentences re-framed in Kaminski's voice. That is what keeps them grounded and under 1 s; an LLM rewrite would read more naturally but costs about 1–2 s per call. `crew.py` shows how to plug one in.
- The fallback rate depends on the query mix: 12 of the 31 test queries are out of scope by design.
- "Encryption is used to securely store passwords" is delivered because the textbook says so. Grounding guarantees faithfulness to the source, not correctness of the source.
