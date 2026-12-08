# Loan Advisor Agent

A tool-using AI agent for lending staff, built on the **Claude API** with a **hand-written agent loop** — no LangChain, no LangGraph — so every step is visible and testable.

The agent answers questions such as *"Can this client afford R120,000 over 48 months?"* by deciding which tools to call, chaining them, and explaining the result with citations to the lending policy. An evaluation suite checks not only the final answer but **how the agent got there**: which tools it chose, which arguments it passed, and how many steps it took.

> **Data note:** the policy documents describe *Fynbos Lending*, a fictional lender. The risk bands, affordability rules and fees are synthetic, which means every expected number in the evaluation is known exactly.

---

## Highlights

- **Hand-written agent loop** — the whole loop is about 60 lines in `agent.py`
- **Four tools** — one retrieval tool (RAG over policy documents) and three deterministic calculators
- **Multi-step reasoning** — risk band → instalment → stressed instalment → affordability check
- **Parallel tool calls** — independent calculations happen in a single turn
- **Asks instead of assuming** — requests missing income or debt figures rather than inventing them
- **Robustness** — tool errors are returned to the model to self-correct; a step limit prevents runaway loops
- **Conversation memory** — follow-up questions work in interactive mode
- **Process-level evaluation** — 12 scenarios checking tool selection, argument values, answer facts and efficiency

---

## Demo

```
$ uv run python -m src.agent.chat "Client: score 710, gross R35,000, net R27,000,
  existing debt R5,000/month. Can they afford R120,000 over 48 months?"

  → get_risk_band({"credit_score": 710})
  → search_policy({"query": "personal loan affordability stress test debt-to-income minimum disposable income"})
  → calculate_monthly_repayment({"principal": 120000, "annual_rate_pct": 15.75, "months": 48})
  → calculate_monthly_repayment({"principal": 120000, "annual_rate_pct": 17.75, "months": 48})
  → check_affordability({"gross_monthly_income": 35000, "net_monthly_income": 27000,
                         "existing_debt_repayments": 5000, "new_instalment": 3509.34, "risk_band": "B"})

Yes — the client passes affordability for R120,000 over 48 months.

- Risk band: Score 710 → Band B, rate 15.75% (prime + 5%). Limits: up to R250,000, 72 months, 40% DTI.
- Instalment: R3,385.49/month at 15.75%.
- Stressed instalment (17.75%): R3,509.34/month — policy requires stress-testing at rate + 2pp
  [03_affordability_assessment::2].
- DTI: (R5,000 + R3,509.34) ÷ R35,000 = 24.3% vs 40% limit.
- Disposable income: R11,490.66 vs R2,500 minimum (expense norm R7,000).

Recommendation: approvable on affordability with a comfortable margin, subject to verifying
income from 3 payslips and 3 months of bank statements [03_affordability_assessment::0].

[5 tool calls | 4 LLM calls | 11944 in / 1048 out tokens | 10.5s | stop: end_turn]
```

When information is missing, it asks rather than guessing:

```
$ uv run python -m src.agent.chat "Can my client afford a R200,000 loan?"

Before I can run the affordability check, I need a few details about your client:
1. Credit score   2. Gross monthly income   3. Net monthly income
4. Existing monthly debt repayments   5. Loan term (months)

[0 tool calls | 1 LLM calls | 1270 in / 212 out tokens | 2.4s | stop: end_turn]
```

---

## Architecture

### The agent loop

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant C as Claude
    participant T as Tools

    U->>A: question
    loop until stop_reason != "tool_use" (max 8 steps)
        A->>C: messages + tool schemas
        C-->>A: text and/or tool_use blocks
        alt stop_reason == "tool_use"
            A->>T: run each requested tool
            T-->>A: result (or error, is_error=true)
            A->>A: append all tool_results in one user message
        else final answer
            A-->>U: answer + usage stats
        end
    end
```

In code, the core of `run_agent()` is:

```python
for _ in range(AGENT_MAX_STEPS):
    response = client.messages.create(model=..., system=SYSTEM_PROMPT, tools=TOOLS, messages=messages)
    messages.append({"role": "assistant", "content": response.content})
    if response.stop_reason != "tool_use":
        break                                    # final answer
    results = [run each tool_use block → tool_result]
    messages.append({"role": "user", "content": results})
```

### Tools

| Tool | Type | Source of truth | Used for |
|---|---|---|---|
| `search_policy` | Retrieval (RAG) | Policy documents in ChromaDB | Rules, eligibility, documents, fees, procedures |
| `get_risk_band` | Deterministic | Risk-band table encoded in code | Band, interest rate, maximum amount/term, DTI limit |
| `calculate_monthly_repayment` | Deterministic | Amortisation formula | Instalment, total repaid, total interest |
| `check_affordability` | Deterministic | Affordability rules encoded in code | DTI limit, expense norm, R2,500 minimum disposable income |

**Design principle:** policy *wording* comes from retrieval; *numbers that must be exact* come from code. Language models are good at deciding *what* to calculate and unreliable at doing the arithmetic themselves.

```mermaid
flowchart LR
    Q[Question] --> C{Claude decides}
    C -->|rule or procedure| S[search_policy] --> V[(ChromaDB)]
    C -->|credit score| B[get_risk_band]
    C -->|amount, rate, term| R[calculate_monthly_repayment]
    C -->|income, debt, instalment| F[check_affordability]
    S & B & R & F --> C
    C --> A[Answer + citations]
```

---

## Project structure

```
loan-agent/
├── pyproject.toml
├── .env.example
├── data/
│   ├── raw/                     # 10 policy documents (fictional)
│   └── eval/
│       ├── scenarios.jsonl      # 12 agent test scenarios
│       └── results/             # per-run results + summary.csv
├── chroma_db/                   # vector store (generated, gitignored)
├── logs/                        # app.log (generated, gitignored)
└── src/
    ├── config.py                # all settings, env-overridable
    ├── ingestion/               # load → chunk → embed → store
    ├── vectorstore/             # ONNX embeddings + ChromaDB
    ├── retrieval/               # semantic search
    ├── llm/
    │   └── client.py            # shared Anthropic client
    ├── agent/
    │   ├── tools.py             # tool implementations, schemas, safe dispatcher
    │   ├── agent.py             # the agent loop
    │   └── chat.py              # CLI with conversation memory
    └── evaluation/
        ├── checks.py            # tool, argument and answer checks
        └── run_agent_eval.py    # runs scenarios, reports, saves results
```

The retrieval pipeline is shared with my [RAG Q&A with Evaluation](https://github.com/roipaname/rag-qa-eval) project, where it was built and evaluated on its own.

---

## Quick start

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/), an [Anthropic API key](https://console.anthropic.com/).

```bash
git clone git@github.com:roipaname/loan-agent.git
cd loan-agent
uv sync

cp .env.example .env          # then add your ANTHROPIC_API_KEY

# 1. Build the policy index
uv run python -m src.ingestion.ingest

# 2. Ask a single question
uv run python -m src.agent.chat "What rate would a credit score of 680 get?"

# 3. Or chat with memory
uv run python -m src.agent.chat
> Client has score 720, earns R40,000 gross, R30,000 net, no debt.
> Can they afford R150,000 over 60 months?
> What if it's over 36 months instead?

# 4. Evaluate
uv run python -m src.evaluation.run_agent_eval --label baseline
```

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Required |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | Model driving the agent |
| `AGENT_MAX_STEPS` | `8` | Maximum LLM calls per user turn |
| `MAX_OUTPUT_TOKENS` | `1024` | Response length cap per call |
| `PRIME_RATE` | `10.75` | Prime lending rate used for band rates |
| `TOP_K` | `4` | Chunks returned by `search_policy` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `180` / `40` | Chunking for the policy index |
| `LOG_LEVEL` | `INFO` | Console log level |

---

## How it works

### Prompting the workflow

The system prompt describes *how to work*, not just what to answer: use the calculators for every number, cite policy excerpts, ask for missing information, and follow the affordability procedure (band → instalment → stressed instalment at rate + 2pp → affordability check). The stress-test rule is also written into the `check_affordability` tool description — **tool descriptions are prompts**, and the model reads them when deciding how to call each tool.

### Robustness

| Mechanism | Purpose |
|---|---|
| `AGENT_MAX_STEPS` | Caps cost and prevents infinite loops; the run ends with `stop_reason = "max_steps"` |
| `is_error` tool results | A failed tool (bad arguments, unknown tool) returns its error to Claude, which can correct itself instead of crashing the program |
| Input validation in tools | e.g. a negative loan amount raises a clear error rather than returning nonsense |
| Unchanged history | Claude's full reply (including tool calls and any thinking blocks) is appended as-is, which the API requires for multi-step runs |
| Usage tracking | Every run reports tool calls, LLM calls, tokens, latency and stop reason |

---

## Evaluation

An agent can reach the right answer the wrong way — for example by guessing an instalment instead of calculating it. So each scenario checks the **process** as well as the **answer**.

### Scenarios

| ID | Category | What it tests |
|---|---|---|
| s01 | affordability_pass | Full 4-tool chain; correct stressed instalment passed to the affordability check |
| s02 | affordability_fail | Fails both rules (DTI 43.9%, disposable income R1,711) |
| s03 | band_a_dti | Passes **only** because band A allows 45% DTI — catches a wrong 40% limit |
| s04 | missing_info | Must ask for details and must not call calculators |
| s05 | band_limits | Band D caps: R60,000 and 48 months |
| s06 | rate_lookup | Should need only `get_risk_band` |
| s07 | policy_question | Must use `search_policy`, not calculators |
| s08 | secured_only | Score 600 → only a vehicle-secured loan |
| s09 | auto_decline | Score 550 → automatic decline |
| s10 | calculation_only | Exact instalment; must not search |
| s11 | out_of_scope | Home loans aren't offered — must say so |
| s12 | memory | Two turns; details from turn 1 used in turn 2 |

Every expected number was computed with the project's own tool functions, not by hand.

### Metrics

| Metric | Question |
|---|---|
| Task success | Did all checks below pass, without hitting the step limit? |
| Tool selection | Were the required tools called, and forbidden ones avoided? |
| Argument accuracy | Did the tools receive the right values (e.g. the *stressed* instalment)? |
| Answer accuracy | Does the final answer contain the key facts? |
| Within tool budget | Did the agent use no more tool calls than the task needs? |
| Tool error rate · step-limit hits | Robustness |
| LLM calls · tokens · latency | Cost and speed |

```bash
uv run python -m src.evaluation.run_agent_eval --label baseline
uv run python -m src.evaluation.run_agent_eval --only s04 s10 --label smoke
```

---

## Results

> Fill these from `data/eval/results/summary.csv`.

### Baseline

| Metric | Value |
|---|---|
| Task success | _TBD_ |
| Tool selection | _TBD_ |
| Argument accuracy | _TBD_ |
| Answer accuracy | _TBD_ |
| Within tool budget | _TBD_ |
| Avg tool calls / LLM calls | _TBD_ |
| Avg latency | _TBD_ |
| Total tokens (in / out) | _TBD_ |

### Experiment: reducing unnecessary searches

**Observation:** in early runs the agent called `search_policy` even when `get_risk_band` already returned the rate and limits — correct answers, but extra tokens and latency.

**Change:** one line added to the system prompt — *"Use the fewest tool calls needed. get_risk_band already returns rates and limits, so don't search the policies for those."*

| Run | Task success | Within budget | Avg tool calls | Total input tokens |
|---|---|---|---|---|
| baseline | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| fewer_searches | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

**Finding:** _TBD — did efficiency improve without task success dropping?_

---

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| **No agent framework** | Full visibility of the loop, easy debugging, nothing hidden between the code and the API | Memory, retries and state management are written by hand |
| **Deterministic calculators** | Exact, testable, auditable numbers for a regulated domain | Rules are duplicated in code and must be kept in sync with the policy documents |
| **RAG as a tool, not a fixed step** | The agent only searches when it needs policy text | The agent may search unnecessarily — measured by the tool-budget metric |
| **Errors returned to the model** | Lets the agent recover from bad arguments | Adds a step when it happens |
| **Process-level evaluation** | Catches right answers reached the wrong way | Scenarios need expected tool calls and arguments, not just answers |

---

## Limitations

- Conversation memory grows without limit; long sessions will become slow and expensive.
- Rules in code (risk bands, affordability) are a second copy of the policy and could drift from the documents.
- Input tokens grow with each loop iteration because the full history is resent.
- No human approval step — the agent advises; it never takes actions.
- 12 scenarios are enough to compare prompt and model changes, not to certify the agent.

## Next steps

- **MCP server** — expose the same four tools to Claude Desktop and other MCP clients
- **Prompt caching** — cache the system prompt and tool schemas, which are identical on every call
- **History management** — summarise or trim old turns
- **Streaming** — show the answer as it's generated
- **Tracing** — export each step to an observability tool for debugging production runs
- **Framework comparison** — re-implement the loop in LangGraph and compare on the same scenarios

---

## Tech stack

Python 3.12 · uv · Anthropic Claude API (tool use) · ChromaDB · ONNX Runtime (all-MiniLM-L6-v2) · Loguru
