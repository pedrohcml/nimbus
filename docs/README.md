# nimbus

A customer-support agent for **Nimbus Exchange**, a fictional Brazilian crypto exchange. It answers in English or Portuguese, looks up transactions, opens disputes, requests refunds, escalates to a human and answers policy questions.

This is a personal portfolio project and a test ground for agent engineering ideas: every change is measured before it is kept, and experiments that did not make it are documented. Work in progress.

## Stack

- **Agent:** LangGraph state graph with a human-in-the-loop interrupt for sensitive actions
- **Model:** Gemma 4 12B, served locally by Ollama
- **Tools:** an MCP server in front of a mock SQLite backend
- **Retrieval:** Pinecone with integrated `multilingual-e5-large` embeddings
- **Tooling:** uv, pytest, ruff, pre-commit (with gitleaks), poethepoet

## How a turn works

```
customer message
  → input guard (rule-based; blocks prompt injection before the model sees it)
  → agent (Gemma) ⇄ tools via MCP
      → refunds and disputes pause the graph; code, not the model,
        writes the confirmation question with the exact amount
  → answer
```

## What is done

| Stage | What |
|---|---|
| 1. Mock backend | SQLite schema, seeded fictional customers and transactions, business services (refund approval threshold, split-refund bypass fixed) |
| 2. MCP server | `get_transaction`, `open_dispute`, `request_refund`, `escalate`, `search_policies`. Every tool is scoped to the session's customer, and the server computes the facts the model would otherwise guess (delays, refundable amount) |
| 3. LLM agent | System prompt, tool loop, JSONL traces of every step (model reasoning included) |
| 4. Eval harness | Multi-turn YAML cases with per-turn checks (tools called and not called, arguments, answer patterns), SQL checks on the database after the conversation, and automatic checks on every answer (no invented IDs, no internal field names, right language). Reports record model, prompt hash and sampling |
| 5. LangGraph + confirmation | Graph with checkpointer per conversation; refunds and disputes wait for the customer's explicit "yes"; confirmation question in the customer's language |
| 6. RAG | 13 versioned Markdown policies with effective dates; search filtered to the versions in force on the server's date; offline retrieval benchmark |
| 6.1 Local model | Moved from gpt-oss-120b on Groq (daily token quota allowed about one eval run per day) to Gemma 4 12B on Ollama, and re-measured |
| 7. Router and specialists | LLM intent router plus specialist subgraphs with least-privilege tools. Measured, then removed from the graph (see Experiments) |
| 7.4 Input guard | Rule-based guard (English and Portuguese) for instruction override, prompt extraction, role override, authority claims and system-access requests. Blocked messages get a fixed answer in the customer's language and never reach the model. On by default; `--no-guard` in evals to compare |

## Results so far

**Retrieval** (61 labeled questions, 46 English and 15 Portuguese):

| Retriever | recall@5 | MRR |
|---|---|---|
| Pinecone, section chunks (kept) | 0.98 | 0.90 |
| BM25 | 0.59 | — |

Hybrid search (reciprocal rank fusion) fixed 1 question and broke 10; a bge reranker tied at the cost of one more call per search. Neither was kept.

**Agent** (61 multi-turn cases in 7 categories, 3 runs each):

| Configuration | Passed |
|---|---|
| Single agent | 169 / 183 (92%) |
| Router + specialists | 171 / 183, about 15% slower |

An A/A test differed by 3 runs, so the two configurations are tied within noise.

## Experiments kept but not used by the agent

- `nimbus/router/`: LLM intent router with its own offline evaluation (`poe route-eval`)
- `nimbus/agent/specialists.py`: the intent → tools and prompt-sections table from the specialist experiment
- `nimbus/rag/retrieval.py`, `nimbus/rag/rerank.py`: BM25, hybrid RRF and reranker, still runnable through the retrieval benchmark

## Running it

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) with `gemma4:12b`, and a Pinecone API key.

```bash
uv sync
cp .env.example .env          # fill in PINECONE_API_KEY; the rest is optional
ollama pull gemma4:12b        # set OLLAMA_CONTEXT_LENGTH=16384: the default context truncates the prompt

uv run poe demo-db            # create and seed the demo database
uv run poe rag-ingest         # index the policies in Pinecone
uv run poe chat               # talk to the agent
```

| Command | What it does |
|---|---|
| `uv run poe test` | Unit tests (no network, no model) |
| `uv run poe lint` | ruff |
| `uv run poe eval` | Agent eval suite (`--runs`, `--case`, `--category`, `--no-guard`) |
| `uv run poe rag-eval` | Retrieval benchmark |
| `uv run poe route-eval` | Router evaluation |
| `uv run poe serve` | MCP server on its own |

All data in the seed is fictional. Keys live only in `.env`, which is never committed.

## Layout

```
src/nimbus/
  agent/        graph, prompts, confirmation, language detection, chat
  backend/      SQLite schema, seed, services
  mcp_server/   MCP tools and per-session scoping
  rag/          chunking, retrieval, Pinecone store, benchmark
  guardrails/   input guard
  evals/        dataset, checks, runner, reports
  router/       intent router (experiment)
policies/       versioned policy documents
evals/          eval datasets and reports
docs/           DECISIONS.md: every design decision and its numbers
```

## Next

- Labeled guard dataset: attacks and legitimate-but-suspicious messages, measuring both blocked attacks and wrongly blocked customers
- Output guard: claimed actions must match tools actually called
- Guard comparison: rules vs. TF-IDF and embedding classifiers vs. an LLM guard
- Trajectory evals and a held-out set; binary LLM judges validated against human labels (TPR/TNR)
- FastAPI with streaming, load test, Langfuse tracing, latency and cost

See [docs/DECISIONS.md](docs/DECISIONS.md) for the reasoning behind each step.