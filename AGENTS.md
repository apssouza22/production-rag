# AI Agent Development Guide

Guidelines for AI agents working on this production-grade Agentic RAG system.

## Project Overview

A production-ready RAG platform for arXiv CS.AI papers, built with:

- **FastAPI** — REST API with dependency injection
- **LangGraph** — Agentic workflows (guardrails, grading, query rewrite)
- **OpenSearch** — Hybrid retrieval (BM25 + vector + RRF)
- **PostgreSQL** — Paper metadata and content
- **OpenAI** — Direct LLM API (Chat Completions)
- **Langfuse** — RAG pipeline observability
- **Apache Airflow** — Ingestion orchestration

Read [docs/ARTICLE.md](docs/ARTICLE.md) for architectural reasoning before making structural changes.

---

## Code Organization: Domain Structure, Not Technical Layers

**Organize code by business capability (domain), not by technical role.**

### Do this (domain-oriented)

Group everything a capability needs in one place:

```
src/
├── api/                          # Thin HTTP adapters only
├── agents/                       # LangGraph agent bounded contexts
│   ├── fusionsearch/             # Agentic RAG graph, nodes, tools, schemas
│   ├── knowledgerouter/          # Multi-source routing agent
│   └── texttosql/                # SQL agent
└── domain/                       # Shared infrastructure & business domains
    ├── rrf/                      # Hybrid chunk index, RRF search, query builder
    ├── search/                   # SearchService (hybrid retrieval + rerank + dual_search)
    ├── kg/                       # Optional dual-level knowledge graph
    ├── opensearch/               # OpenSearch transport client
    ├── llm/                      # LLMClient protocol + factory
    ├── jinaai/                   # Jina embeddings + cross-encoder client (optional rerank)
    ├── indexing/                 # Chunking, contextualization
    ├── arxiv_ingestion/          # Fetch, parse, index pipeline
    ├── paper/                    # Persistence models + repository
    ├── agent_fault_tolerance/    # Retry, timeout, error-handler policies
    └── ...
```

Each domain folder typically contains its own `client.py`, `factory.py`, `config.py`, `schemas.py`, and `exceptions.py` as needed. Colocate logic with the capability it serves.

### Do not do this (technical-layer layout)

Avoid splitting the same feature across horizontal layers:

```
# ❌ Anti-pattern — do not introduce or extend this structure
src/
├── controllers/
├── services/
├── repositories/
├── models/
└── schemas/
```

A new retrieval feature belongs under `domain/rrf/` and/or `domain/search/` (or the relevant agent under `agents/`), not spread across `services/` and `repositories/`.

### Where new code goes

| What you're adding | Location |
|--------------------|----------|
| New HTTP endpoint | `src/api/` — delegate to domain or agent services |
| New LangGraph agent or node | `src/agents/<agent-name>/` |
| New external integration | `src/domain/<integration>/` with `make_*` factory |
| Cross-cutting policy (retry, timeout) | `src/domain/agent_fault_tolerance/` |
| Agent-specific schemas/prompts | Inside the agent's folder, not a global `schemas/` tree |
| Unit tests | Mirror source layout under `tests/unit/domain/` or `tests/api/` |

The `api/` layer should stay thin: validate input, call a service, map the response. Business logic lives in `domain/` and `agents/`.

---

## Architectural Patterns

### Factory functions + dependency injection

- Use `make_*` factory functions to construct services (e.g. `make_opensearch_client`, `make_agentic_rag_service`).
- Wire dependencies in `src/main.py` lifespan → `app.state`.
- Expose FastAPI dependencies via typed aliases in `src/dependencies.py` (e.g. `AgenticRAGDep`).

### LLM abstraction

- Domain code depends on `LLMClient` (`src/domain/llm/protocol.py`), not a provider SDK.
- LLM access is via LangChain `BaseChatModel` from `make_chat_model()` in `src/platform/llm/`.
- Shared RAG prompt logic lives in `src/domain/llm/rag.py`.

### Configuration

- Pydantic Settings with nested env vars and `__` delimiter (e.g. `OPENSEARCH__HOST`, `CHUNKING__CHUNK_SIZE`).
- Settings classes are frozen — config does not mutate at runtime.
- Invalid config must fail at startup, not on first request.

### LangGraph agents

- One folder per agent under `src/agents/`.
- Typical files: `graph.py`, `state.py`, `config.py`, `factory.py`, `schemas.py`, `prompts.py`, `nodes/`.
- Fault-tolerance policies come from `src/domain/agent_fault_tolerance/`.

### Object-oriented design

Apply OO best practices consistently — the codebase favors clear types, protocols, and small cohesive units over loose modules of functions.

- **Single responsibility** — each class or service owns one capability (e.g. transport client vs. search orchestration).
- **Encapsulation** — keep internal state and helpers private; expose behavior through a narrow public API.
- **Depend on abstractions** — use protocols, abstract classes and interfaces (`LLMClient`, injected clients) instead of concrete SDKs at call sites.
- **Composition over inheritance** — wire behavior via constructor injection and delegation; avoid deep class hierarchies unless the domain truly requires them.
- **Cohesion** — colocate data and the operations that use it in the same domain type or service; do not scatter related logic across unrelated modules.
- **Open/closed in practice** — extend behavior with new implementations behind existing protocols or factories, not by editing many call sites.

When adding features, prefer a well-named class or protocol-backed service over growing a file of unrelated helpers.

---

## Code Style

- **Python 3.12** — `requires-python = ">=3.12,<3.13"`
- **Type hints** on all function signatures
- **Pydantic v2** models for request/response validation and agent state
- **Imports at the top of the file** — never inside functions (except where circular imports are unavoidable and already established)
- **Ruff** for linting/formatting — line length 130
- Match existing naming: `snake_case` files, `make_*` factories, domain-specific exception classes
- Keep changes minimal and scoped — reuse existing abstractions before adding new ones

---

## Testing

```bash
make test          # or: uv run pytest
make test-cov      # with coverage
make lint          # ruff + mypy
```

- Unit tests mirror domain layout: `tests/unit/domain/<domain>/`
- API tests live in `tests/api/routers/`
- Use existing fixtures in `tests/conftest.py` and domain-specific `conftest.py` files
- Add tests only when they cover meaningful behavior — avoid trivial assertions

The `evals/` directory is part of the main project. Evals use the root virtualenv and `.env`, and can import from `src` like tests. Run evals from the repo root (`make eval-quick`, `make experiment-eval`).

---

## Essential Commands

```bash
cp .env.example .env    # configure before first run
uv sync                 # install dependencies
make start              # docker compose up --build -d
make health             # verify services
make test               # run pytest
make format             # ruff format
make lint               # ruff check + mypy
```

Key env vars: `OPENAI_API_KEY` (LLM + default embeddings + Decisions rerank), `JINA_API_KEY` (optional cross-encoder rerank / Jina embeddings), `LANGFUSE__*` (optional tracing).

---

## When Making Changes

1. Read the existing implementation in the relevant domain or agent folder first.
2. Place new code in the correct **domain** or **agent** folder — do not create technical-layer directories.
3. Follow the `make_*` factory + FastAPI DI pattern.
4. Keep `api/` handlers thin.
5. Use `LLMClient` protocol for any new LLM usage.
6. Apply object-oriented design: cohesive types, abstractions, and composition — see **Object-oriented design** above.
7. Run `make lint` and `make test` before finishing.
8. Update tests in the mirrored path under `tests/`.

---

## Key References

| Resource | Path |
|----------|------|
| Architecture deep dive | [docs/ARTICLE.md](docs/ARTICLE.md) |
| Onboarding & service access | [docs/onboarding.md](docs/onboarding.md) |
| OpenSearch retrieval layer | [docs/opensearch-search.md](docs/opensearch-search.md) |
| Decisions / System 1 reranking | [docs/decisions-reranking.md](docs/decisions-reranking.md) |
| Dual-level knowledge graph | [docs/knowledge-graph.md](docs/knowledge-graph.md) |
| Evals framework | [evals/README.md](evals/README.md) |
| Evals architecture | [docs/evals.md](docs/evals.md) |
| Interactive API docs | http://localhost:8000/docs (when stack is running) |


# Task execution plan
Important: Always plan the task step by step before writing code. Ask for permission to proceed with the plan.
Important: Before proceed with the plan, create a new file named `.agents/plans/name-of-the-task.md`. Based on the approved plan, list all necessary implementation steps as GitHub-style checkboxes (`- [ ] Step Description`). Use sub-bullets for granular details within each main step.

- Plans should be detailed enough to execute without ambiguity
- Each task in the plan must include at least one validation test to verify it works
- Assess complexity and single-pass feasibility - can an agent realistically complete this in one go?
- Ask questions if unsure about anything
- Include a complexity indicator at the top of each plan:
  ✅ Simple - Single-pass executable, low risk
  ⚠️ Medium - May need iteration, some complexity
  🔴 Complex - Break into sub-plans before executing

**CRITICAL: After you successfully complete each step, you MUST update the `.agent/plans/name-of-the-task.md` file by changing the corresponding checkbox from `- [ ]` to `- [x]`.**
Only proceed to the *next* unchecked item after confirming the previous one is checked off in the file. Announce which step you are starting.

# Pull requests
When writing PR descriptions, summarize the current topic of conversation visually. Pick the smallest view that makes the key point clear.
