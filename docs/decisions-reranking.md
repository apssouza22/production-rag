# Reranking with Decisions Models (System 1 Judgements)

This article explains how the production RAG stack reorders OpenSearch candidates **after** hybrid recall, using **instruction-following decision models** instead of a frozen cross-encoder. The default path is the Decisions API (`Noul` yes/no probabilities) wired in `src/platform/rerank/` and consumed by `SearchService` in `src/domain/search/service.py`.

The design aligns with the steerable, criteria-based reranking pattern described in MindStudio’s [JEV as a Steerable Reranker: A Practical RAG Guide](https://www.mindstudio.ai/blog/jev-reranker-rag). That post argues for small decision models that follow **written criteria** at inference time; this codebase implements the same idea through LangChain’s portable `Noul` / `Choice` types and either OpenAI Decisions or TypeSafe/JEV (`DECISIONS_PROVIDER=typesafe`). The sections below map their workflow to **this repository’s** modules, env vars, and defaults—not a reprint of their notebook.

Related docs: [How OpenSearch Powers Retrieval](opensearch-search.md) (recall), [ARTICLE.md](ARTICLE.md) §5 (full agent retrieval story).

---

## 1. Why rerank at all

Hybrid search (BM25 + kNN fused with RRF) optimizes **recall**: surface plausible chunks quickly. RRF ranks are not calibrated “does this passage answer the question under *today’s* rules?” scores.

Reranking runs on a **small pool** (default `top_k × 2` from `SearchService`) and reorders for **precision** at the top of the context. Consumers include:

- Fusionsearch `tool_retrieve` → `SearchService.search_rrf()`
- `POST /api/v1/rerank-search`
- Retrieval confidence (`rerank_score` when `rerank_applied`)
- `evals/experiments` via `make_rerank_search_service()`

On failure or missing credentials, `SearchService` keeps the OpenSearch order and logs a warning—the same degrade-don’t-fail posture as embedding outages on hybrid search.

---

## 2. Steerable classifiers vs cross-encoders (and vs full LLM rerankers)

MindStudio’s JEV article contrasts three rerank families. This table is the same framing, with **how we implement each**:

| Approach | Idea | In this repo |
|--------|------|----------------|
| **Cross-encoder** | Pairwise relevance baked into model weights; fast, static | `RERANK__PROVIDER=jina` → `JinaRerankerClient` |
| **LLM reranker** | General model reads query + chunk and emits a judgment in prose | Not a first-class rerank provider; avoid using `AGENT_MODEL` chat for every chunk at scale |
| **Steerable classifier** | Binary (or choice) decisions under **criteria you edit**; probabilities for rank + threshold | **Default:** `RERANK__PROVIDER=decisions` → `DecisionsRerankerClient` |

**Steerability** is the practical payoff from the JEV guide: vector similarity and BM25 measure closeness, not “correct under current policy.” When definitions of relevance change—prefer primary sources over surveys, require numbers for benchmarking questions, deprioritize outdated API names—you change `RERANK__INSTRUCTION`, not embeddings or cross-encoder weights. Cross-encoders remain excellent when relevance is stable and you want a specialised multilingual encoder; see §9.

External benchmark (their BM25 + JEV rerank demo, not this arXiv stack): top-1 accuracy reportedly moved from **21% → 54%** with reranking only ([source](https://www.mindstudio.ai/blog/jev-reranker-rag)). Treat that as motivation to measure your own partition via `evals/experiments`, not as a guarantee for CS.AI papers.

---

## 3. Primitives: JEV vocabulary ↔ LangChain ↔ this codebase

JEV exposes **null** (binary), **choice** (pick among options with criteria), and **score ladder** (graded buckets). LangChain Decisions mirrors that with `Noul`, `Choice`, and provider-specific extensions. We use them through `src/platform/decisions/`:

| JEV / blog term | LangChain type | Rerank role here | Other agent uses |
|-----------------|----------------|------------------|------------------|
| **null** (true/false) | `Noul` | **One per candidate chunk**; yes-probability → `relevance_score` | Guardrail in-scope, document grading, abstention judge |
| **choice** ranker | `Choice` | Not used in `DecisionsRerankerClient` (sorting is by `Noul` score) | Knowledge-router classify, eval judges |
| **criteria** | Text in `Noul.instructions` / `Choice` criteria | `RERANK__INSTRUCTION` with `{document}` placeholder | Per-node prompts in `agents/*/prompts.py` |
| **state** | Decisions `State` | User **query** string passed to `backend.ainvoke(query, questions)` | Grading context strings |

**Reranking in this project is “repeated binary classification, then sort.”** That matches the blog’s description of reranking as classification dressed as sorting; we do not call JEV’s choice-ranker primitive for the hybrid retrieval path—only batched `Noul` predicates.

**Backends:**

- `DECISIONS_PROVIDER=openai` (default) — OpenAI Decisions via `OpenAIDecisionBackend`
- `DECISIONS_PROVIDER=typesafe` — **JEV / TypeSafe** via `TypeSafeDecisionBackend` (`uv sync --group typesafe`, `TYPESAFE_API_KEY`)

Same `DecisionsRerankerClient` code path for both; only the HTTP client changes.

---

## 4. Criteria-based pipeline (blog workflow → production wiring)

The MindStudio setup is retrieve → define criteria → score → threshold → reorder. Here is the same sequence with file paths:

```mermaid
flowchart LR
    R["1. Retrieve<br/>Hybrid RRF<br/>size = top_k × 2"]
    C["2. Criteria<br/>RERANK__INSTRUCTION<br/>+ query as state"]
    S["3. Score<br/>Noul per chunk<br/>batched + concurrent"]
    T["4. Threshold<br/>RERANK__THRESHOLD<br/>optional filter"]
    O["5. Order<br/>top_k to agent"]
    R --> C --> S --> T --> O
```

| Step | Blog intent | Local implementation |
|------|-------------|----------------------|
| 1. Retrieve | BM25 / vector / both | `HybridRrfSearch.search_unified()` inside `SearchService.search_rrf()`; hybrid is default |
| 2. Criteria as policy | Strict true/false boundary in natural language | `DEFAULT_RERANK_INSTRUCTION` in `src/platform/rerank/instruction.py`; override with `RERANK__INSTRUCTION` (must include `{document}`) |
| 3. Score candidates | Calibrated true probability per passage | `DecisionsRerankerClient._score()` → `Noul` per doc, `backend.ainvoke` |
| 4. Threshold | Drop low-confidence chunks | `RERANK__THRESHOLD` + `apply_threshold_and_top_n()`; `filter()` API for stricter cutoff (default 0.5) |
| 5. Policy change | Rewrite criteria only | Edit env/instruction; no re-embed, no reranker retrain |

**Passage text:** scoring uses **`chunk_text`**, not `contextualized_text`—same rule as cross-encoders: the model should judge the actual excerpt, not the LLM-generated situating sentence (see [ARTICLE.md](ARTICLE.md) §4).

---

## 5. `DecisionsRerankerClient`: scoring and concurrency

Default settings: `RerankSettings.provider = "decisions"` in `src/config.py`.

1. For each candidate, build `Noul(instructions=instruction.format(document=chunk_text))`.
2. Pass **query** as Decisions state.
3. Split candidates into batches of `RERANK__DECISIONS_BATCH_SIZE` (default `5`).
4. Run up to `RERANK__DECISIONS_MAX_CONCURRENCY` (default `4`) `ainvoke` calls in parallel (`asyncio.Semaphore` + `gather`).
5. Map yes-probabilities to `relevance_score`; refusals → `0.0`.
6. Sort by score, apply threshold, return `top_n`.

The MindStudio post reports a large wall-clock win from parallel pools (e.g. batch workload ~40s sequential vs ~7.6s with 64 concurrent requests). We expose the same knob at production-safe defaults—raise concurrency when your provider rate limits allow; tune batch size to balance HTTP overhead vs payload size.

```123:167:src/platform/rerank/providers/decisions.py
    async def _score_batch(
        self,
        backend: DecisionBackend,
        query: str,
        batch: list[tuple[int, str]],
        *,
        semaphore: asyncio.Semaphore,
    ) -> list[tuple[int, float, str]]:
        questions = {
            f"doc_{index}": Noul(instructions=self._instruction.format(document=text))
            for index, text in batch
        }
        async with semaphore:
            response = await backend.ainvoke(query, questions)
        return self._nouls_to_scored(batch, response.nouls, response.refusal_names())

    async def _score(
        self,
        query: str,
        documents: list[str],
        *,
        model: str | None = None,
    ) -> list[tuple[int, float, str]]:
        ...
        batch_results = await asyncio.gather(
            *[self._score_batch(backend, query, batch, semaphore=semaphore) for batch in batches]
        )
```

**Model resolution:** empty `RERANK__MODEL` → `DECISIONS_MODEL` → `AGENT_MODEL`. **Credentials:** OpenAI key or TypeSafe key per `DECISIONS_PROVIDER`.

**Example criteria** (steerable rerank, inspired by the blog’s “direct answer vs keyword overlap” rule):

```bash
RERANK__INSTRUCTION=Return true only if this passage directly answers the user query with specific content, not merely shared keywords. Passage: {document}
```

---

## 6. Cross-encoder path (Jina)

Set `RERANK__PROVIDER=jina` and `JINA_API_KEY`. Factory: `JinaRerankerClientAdapter` → `jina-reranker-v2-base-multilingual`.

Choose Jina when relevance is **static**, you want a dedicated multilingual cross-encoder, or you already use Jina embeddings end-to-end. KG evidence rerank (`KG__CHUNK_RERANK_*`) still calls Jina directly and ignores `RERANK__PROVIDER`; see [knowledge-graph.md](knowledge-graph.md).

| Aspect | Jina (`RERANK__PROVIDER=jina`) | Decisions / JEV (`decisions`, default) |
|--------|--------------------------------|----------------------------------------|
| Steerability | Fixed relevance function | Criteria via `RERANK__INSTRUCTION` |
| Output | Cross-encoder relevance score | `Noul` probability in `[0, 1]` |
| Latency | One rerank HTTP call over N texts | ceil(N / batch_size) invokes, parallel cap |
| Credentials | `JINA_API_KEY` | `OPENAI_API_KEY` or `TYPESAFE_API_KEY` |

---

## 7. End-to-end flow in `SearchService`

```mermaid
flowchart TD
    Q["Query"] --> OS["HybridRrfSearch.search_unified<br/>size = top_k × multiplier"]
    OS --> H["Candidate hits<br/>chunk_text"]
    H --> R{"rerank_enabled AND<br/>RerankerClient configured?"}
    R -->|"no"| T["after_rerank = first top_k hits"]
    R -->|"yes"| P["RerankerClient.rerank"]
    P --> OK["after_rerank by relevance_score"]
    P -->|exception| FB["Fusion order, rerank_applied=false"]
    T --> OUT["DocumentSearchResult"]
    OK --> OUT
    FB --> OUT
```

Over-fetch multiplier defaults to `2` (`RerankSearchConfig.rerank_candidate_multiplier`). `SearchService` calls `rerank()`, not `filter()`, unless you use the rerank client elsewhere with explicit filter semantics.

---

## 8. Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `RERANK__PROVIDER` | `decisions` | `decisions` or `jina` |
| `RERANK__MODEL` | empty | Override decisions/Jina model |
| `RERANK__INSTRUCTION` | See `.env.example` | Executable criteria (`{document}` required) |
| `RERANK__THRESHOLD` | unset | Drop scores `≤` threshold after sort |
| `RERANK__DECISIONS_BATCH_SIZE` | `5` | `Noul` count per `ainvoke` |
| `RERANK__DECISIONS_MAX_CONCURRENCY` | `4` | Parallel Decisions/JEV requests |
| `DECISIONS_PROVIDER` | `openai` | `openai` or `typesafe` (JEV) |
| `DECISIONS_MODEL` | empty | Shared with grading nodes |
| `JINA_API_KEY` | — | Required for `jina` rerank / KG chunk rerank |

OpenAI dev example:

```bash
RERANK__PROVIDER=decisions
OPENAI_API_KEY=sk-...
```

JEV / TypeSafe example (closest to the MindStudio JEV article):

```bash
RERANK__PROVIDER=decisions
DECISIONS_PROVIDER=typesafe
TYPESAFE_API_KEY=...
# uv sync --group typesafe
```

Custom rerank backends: `register_reranker_provider()` in `src/platform/rerank/registry.py`.

---

## 9. Other steerable decision points (beyond rerank)

The JEV post notes the same binary/classifier pattern elsewhere in RAG. This repo already uses `src/platform/decisions` for:

| Stage | Decision | Type |
|-------|----------|------|
| Query guardrail | In scope for arXiv CS.AI? | `Noul` |
| Document grading | Are retrieved chunks relevant? | `Noul` |
| Abstention judge | Is the answer grounded enough to show? | `Noul` |
| Knowledge router | Which source to use? | `Choice` |
| Eval metrics (`evals/experiments`) | Context precision / relevance judges | `Noul` / `Choice` |

Reranking shares credentials, model resolution, and backend factory with those nodes—so steering retrieval criteria and steering grading behavior stay in one operational surface (`DECISIONS_*`, `RERANK__*`).

---

## 10. HTTP entry points and operations

| Entry | Rerank? |
|-------|---------|
| `POST /api/v1/rerank-search` | Yes |
| Agent `tool_retrieve` | Yes |
| `POST /api/v1/hybrid-search` | No (recall only) |
| `POST /api/v1/kg-retrieval/debug` | Optional Jina on KG chunks only |

**Tuning:** tighten `RERANK__INSTRUCTION` before raising `top_k`; use threshold when you prefer fewer chunks over marginal hits. **Observability:** track `rerank_applied`, `rerank_score` distribution, and “Reranking failed” warnings—silent skip when `is_configured=False` is easy to miss in metrics.

**Evals:** `evals/experiments` uses the same `RERANK__*` as the API; compare runs after criteria or concurrency changes on a fixed question cache.

---

## 11. Code map

| Concern | Location |
|---------|----------|
| Decisions rerank + concurrency | `src/platform/rerank/providers/decisions.py`, `decisions_batching.py` |
| Instruction validation | `src/platform/rerank/instruction.py` |
| OpenAI / TypeSafe backends | `src/platform/decisions/providers/` |
| Provider factory | `src/platform/rerank/factory.py` |
| Env model | `src/config.py` → `RerankSettings` |
| Orchestration | `src/domain/search/service.py` |
| Tests | `tests/unit/platform/rerank/test_decisions_reranker.py` |

---

## 12. Choosing a provider

- **Default `decisions` + OpenAI** — one key, criteria-steerable rerank, shared with agent grading.
- **`decisions` + `typesafe`** — JEV-style classifiers per the [MindStudio JEV rerank guide](https://www.mindstudio.ai/blog/jev-reranker-rag); same `Noul` rerank code path.
- **`jina`** — mature cross-encoder when criteria steerability matters less than encoder quality or you align with Jina embeddings.

Stack shape unchanged: **cheap fused recall → steerable or cross-encoder precision on a small candidate list**. Reranking cannot fix recall you never fetched; it reorders and optionally filters what hybrid search already returned.

---

## Further reading

- [JEV as a Steerable Reranker: A Practical RAG Guide](https://www.mindstudio.ai/blog/jev-reranker-rag) — criteria-based reranking, concurrency, and benchmarks (external; conceptual reference for this implementation).
- [ARTICLE.md](ARTICLE.md) §5 and §11.2.1 — Decisions in retrieval eval judges and agent nodes.