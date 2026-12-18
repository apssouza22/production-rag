# Reranking with Decisions Models (System 1 Judgements)

This article explains how the production RAG stack reorders OpenSearch candidates **after** hybrid recall, with a focus on the default path: **Decisions API** models that return fast yes/no probabilities (`Noul`) instead of a dedicated cross-encoder. Implementation lives under `src/platform/rerank/` and is consumed by `SearchService` in `src/domain/search/service.py`.

For fusion and BM25/vector recall, see [How OpenSearch Powers Retrieval](opensearch-search.md). For where reranking sits in the full agent story, see [Anatomy of a Production-Grade Agentic RAG System](ARTICLE.md) §5.

---

## 1. Why rerank at all

Hybrid search (BM25 + kNN fused with RRF) is built for **recall**: it must surface plausible chunks quickly across a whole corpus. The scores it produces are rank positions and incompatible raw similarities, not calibrated “how well does this passage answer the question?” signals.

Reranking runs on a **small candidate pool** (by default `top_k × 2` chunks) and reorders them for **precision** at the top of the context window. That ordering feeds:

- The fusionsearch retriever (`SearchService.search_rrf()` via `tool_retrieve`)
- `POST /api/v1/rerank-search`
- Retrieval confidence (`compute_retrieval_confidence` uses `rerank_score` when reranking was applied)
- Local-PDF retrieval evals (`make_rerank_search_service()`)

If reranking fails or is not configured, `SearchService` keeps the OpenSearch order and logs a warning — the same degradation pattern as embedding failures on hybrid search.

---

## 2. Two rerank philosophies: cross-encoder vs System 1 decisions

| Aspect | **Jina cross-encoder** (`RERANK__PROVIDER=jina`) | **Decisions / System 1** (`RERANK__PROVIDER=decisions`, default) |
|--------|---------------------------------------------------|-------------------------------------------------------------------|
| Model role | Bi-encoder retrieval already happened; a **cross-encoder** reads query + passage jointly | A **decision model** answers a binary predicate per passage against query state |
| Output | Continuous relevance score from the rerank API | `Noul` yes-probability in `[0, 1]` per candidate |
| Typical cost profile | Extra vendor (Jina); strong passage-level scoring | Reuses `OPENAI_API_KEY` (or TypeSafe) and the same stack as guardrail / grading |
| Latency shape | One HTTP rerank call over N texts | One Decisions `ainvoke` with N `Noul` questions batched |
| Best when | You want a specialised multilingual cross-encoder and already run Jina for embeddings | You want **production parity** with judgement nodes, fewer API keys, and predicate-style gating |

**System 1** here means “fast, categorical judgement” (relevant or not), not chain-of-thought generation. The Decisions API is designed for that: short instructions, probability out, no long assistant JSON. Cross-encoders are closer to a **System 2** pairwise read — heavier, but sometimes sharper on subtle entailment.

Both providers implement the same `RerankerClient` protocol (`src/platform/rerank/protocol.py`). `make_reranker_client()` in `src/platform/rerank/factory.py` selects the implementation from `RERANK__PROVIDER`.

---

## 3. Default path: `DecisionsRerankerClient`

With default settings (`RerankSettings.provider = "decisions"` in `src/config.py`), `DecisionsRerankerClient` scores each candidate like this:

1. Build one `Noul` per document. The instruction template must include `{document}` (validated at startup).
2. Default instruction: `Is this snippet relevant to answer the given query: {document}`
3. Pass the user **query** as Decisions **state** and all `Noul` questions in a **single** `backend.ainvoke(state, questions)` call.
4. Map each yes-probability to `relevance_score`. Refusals or missing answers score `0.0`.
5. Sort descending, optionally drop scores `≤ threshold`, then take `top_n`.

Core logic:

```113:128:src/platform/rerank/providers/decisions.py
        questions: dict[str, Noul] = {}
        for index, text in enumerate(documents):
            question_id = f"doc_{index}"
            questions[question_id] = Noul(instructions=self._instruction.format(document=text))

        response = await backend.ainvoke(query, questions)
        refusal_names = response.refusal_names()

        scored: list[tuple[int, float, str]] = []
        for index, text in enumerate(documents):
            question_id = f"doc_{index}"
            if question_id in refusal_names or question_id not in response.nouls:
                score = 0.0
            else:
                score = float(response.nouls[question_id])
            scored.append((index, score, text))
```

**Model resolution:** empty `RERANK__MODEL` inherits the decisions model chain (`DECISIONS_MODEL` → `AGENT_MODEL`, via `DecisionsSettingsClient.resolve_model()`). Override per call through `SearchService` / API only when the domain config passes a non-empty `rerank_model`.

**Credentials:** Decisions reranking uses `src/platform/decisions/` — `DECISIONS_PROVIDER=openai` (default) needs `OPENAI_API_KEY`; `typesafe` needs `TYPESAFE_API_KEY` and the optional `typesafe` dependency group.

---

## 4. Jina path (optional)

Set `RERANK__PROVIDER=jina` and `JINA_API_KEY`. The factory wraps `JinaRerankerClient` from `src/domain/jinaai/jina_reranker_client.py` with threshold and default model `jina-reranker-v2-base-multilingual`.

Use Jina when you explicitly want a cross-encoder reranker or already standardise on Jina embeddings (`EMBEDDINGS__PROVIDER=jina`). The **knowledge graph** evidence-chunk rerank path (`KG__CHUNK_RERANK_*`) still calls Jina directly today — it does not go through `RERANK__PROVIDER`; see [knowledge-graph.md](knowledge-graph.md).

---

## 5. End-to-end flow in `SearchService`

```mermaid
flowchart TD
    Q["Query"] --> OS["HybridRrfSearch.search_unified<br/>size = top_k × multiplier"]
    OS --> H["Candidate hits<br/>chunk_text for rerank"]
    H --> R{"rerank_enabled AND<br/>RerankerClient configured?"}
    R -->|"no"| T["after_rerank = first top_k hits"]
    R -->|"yes"| P["RerankerClient.rerank<br/>decisions or jina"]
    P --> OK["after_rerank ordered by relevance_score"]
    P -->|exception| FB["Fallback: fusion order, rerank_applied=false"]
    T --> OUT["DocumentSearchResult"]
    OK --> OUT
    FB --> OUT
```

Important details:

- Reranking uses **`chunk_text`**, not `contextualized_text`. Cross-encoders and relevance predicates read the actual passage; contextualization is for recall, not for this stage (same rationale as in [ARTICLE.md](ARTICLE.md) §4).
- Over-fetch multiplier defaults to `2` (`RerankSearchConfig.rerank_candidate_multiplier`).
- `rerank()` vs `filter()` on the client: `filter()` uses a strict cutoff (default `0.5` when no threshold configured) for drop-below-threshold behaviour; `SearchService` uses `rerank()` with optional `RERANK__THRESHOLD`.

---

## 6. Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `RERANK__PROVIDER` | `decisions` | `decisions` or `jina` (or a registered custom provider) |
| `RERANK__MODEL` | empty | Provider model id; empty → decisions model resolution |
| `RERANK__INSTRUCTION` | See `.env.example` | `Noul` template; must contain `{document}` |
| `RERANK__THRESHOLD` | unset | If set, drop candidates with score `≤` threshold after sorting |
| `DECISIONS_MODEL` | empty | Overrides decisions model for rerank + agent judgement nodes |
| `DECISIONS_PROVIDER` | `openai` | `openai` or `typesafe` |
| `AGENT_MODEL` | `gpt-6-luna` | Fallback when decisions/rerank model unset |
| `JINA_API_KEY` | — | Required only for `jina` rerank provider (and KG chunk rerank / Jina embeddings) |

Example — decisions rerank with OpenAI (typical local dev):

```bash
RERANK__PROVIDER=decisions
OPENAI_API_KEY=sk-...
# optional tuning
# RERANK__INSTRUCTION=Does this passage help answer the query? Passage: {document}
# RERANK__THRESHOLD=0.3
```

Example — switch back to Jina cross-encoder for agent retrieval:

```bash
RERANK__PROVIDER=jina
JINA_API_KEY=jina-...
```

Custom providers: register a builder with `register_reranker_provider()` in `src/platform/rerank/registry.py` and set `RERANK__PROVIDER` to your name.

---

## 7. HTTP and agent entry points

| Entry | Rerank? |
|-------|---------|
| `POST /api/v1/rerank-search` | Yes — full `SearchService.search_rrf()` |
| Agent `tool_retrieve` | Yes — same service |
| `POST /api/v1/hybrid-search` | **No** — raw `search_unified()` only |
| `POST /api/v1/kg-retrieval/debug` | Optional Jina rerank on KG chunks (`KG__CHUNK_RERANK_*`), separate from `RERANK__*` |

To debug ordering, compare `before_rerank` and `after_rerank` in the rerank-search response or inspect Langfuse spans on the agent path.

---

## 8. Tuning and operations

**Instruction design.** The default question is generic. Tighter templates (`Does this CS.AI paper excerpt contain the method or number needed to answer: {document}`) can reduce false positives for narrow tasks. Invalid templates fail at startup via `validate_rerank_instruction()`.

**Threshold.** `RERANK__THRESHOLD` removes weak passages before `top_k` truncation. Useful when you prefer fewer chunks over filling context with borderline hits. Retrieval confidence still uses surviving scores.

**Observability.** Track `rerank_applied`, distribution of `rerank_score`, and fallback warnings (“Reranking failed, using original search order”). A missing API key with `decisions` provider shows up as `is_configured=False` and skips rerank silently — mirror the ARTICLE guidance on visible metrics for silent degradation.

**Evals.** `evals/experiments` retrieves through `make_rerank_search_service()`, so experiment runs honor the same `RERANK__*` settings as the API. Judges already use Decisions by default; aligning rerank provider with judge backend makes regressions easier to interpret.

---

## 9. Code map

| Concern | Location |
|---------|----------|
| Provider selection | `src/platform/rerank/factory.py` |
| Decisions implementation | `src/platform/rerank/providers/decisions.py` |
| Jina adapter | `src/platform/rerank/providers/jina.py` |
| Settings facade | `src/platform/rerank/settings_client.py` |
| Pydantic env (`RERANK__*`) | `src/config.py` → `RerankSettings` |
| Orchestration + fallback | `src/domain/search/service.py` |
| DI wiring | `src/main.py` lifespan, `make_reranker_client()` |
| Unit tests | `tests/unit/platform/rerank/test_decisions_reranker.py` |

---

## 10. Choosing a provider (practical summary)

- **Stay on `decisions` (default)** when you already run OpenAI (or TypeSafe) for agents, want one credential surface, and predicate scores are enough for your domain.
- **Switch to `jina`** when benchmarks show the cross-encoder wins on your corpus, you rely on Jina embeddings end-to-end, or you need the KG path and agent path to share the same rerank vendor.
- **Do not skip rerank** and expect grading to fix recall: downstream nodes only see what retrieval returns; reranking is the last chance to fix ordering before generation.

The retrieval stack remains: **cheap fused recall → expensive top-of-list precision**. Decisions reranking swaps the precision step from a specialised cross-encoder to the same System 1 decision models you already trust for guardrails and document grading.