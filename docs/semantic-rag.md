# Closing the Agentic RAG Gap: Combining Keyword, Semantic, Knowledge Graph, and Ontology-Guided SQL Search

## Contents

- [Where Single-Strategy RAG Breaks Down](#where-single-strategy-rag-breaks-down)
- [The Multi-Strategy Agentic RAG Architecture](#the-multi-strategy-agentic-rag-architecture)
- [Strategy 1: Keyword Search (BM25)](#strategy-1-keyword-search-bm25)
- [Strategy 2: Semantic Search (Vector kNN), RRF Fusion, and Reranking](#strategy-2-semantic-search-vector-knn-rrf-fusion-and-reranking)
- [Strategy 3: Knowledge Graph Search (Dual-Level KG and PathRAG)](#strategy-3-knowledge-graph-search-dual-level-kg-and-pathrag)
- [Strategy 4: Ontology with SQL (Minimal Modeling and Guarded Text-to-SQL)](#strategy-4-ontology-with-sql-minimal-modeling-and-guarded-text-to-sql)
- [Closing the Gap: Agentic Routing, Verification, and Self-Correction](#closing-the-gap-agentic-routing-verification-and-self-correction)
- [How It Works in Practice](#how-it-works-in-practice)
    - [Walkthrough A: Hybrid Keyword and Semantic Search on Research Papers](#walkthrough-a-hybrid-keyword-and-semantic-search-on-research-papers)
    - [Walkthrough B: Knowledge Graph and PathRAG for Cross-Paper Synthesis](#walkthrough-b-knowledge-graph-and-pathrag-for-cross-paper-synthesis)
    - [Walkthrough C: Ontology-Guided SQL for Exact Metrics and Null-Safe Joins](#walkthrough-c-ontology-guided-sql-for-exact-metrics-and-null-safe-joins)
    - [Walkthrough D: Multi-Source Routing and Synthesis on a Hybrid Query](#walkthrough-d-multi-source-routing-and-synthesis-on-a-hybrid-query)
- [Pragmatic Trade-Offs and Value](#pragmatic-trade-offs-and-value)
- [Conclusion](#conclusion)
- [Explore the Reference Implementation](#explore-the-reference-implementation)

---

Most Retrieval-Augmented Generation (RAG) systems start with the same clean recipe: split documents into chunks, embed them into a vector store, retrieve the top-N passages by cosine similarity, and ask a language model to write an answer.

It demos well. Then real users arrive with questions that do not behave like neat paragraph-similarity lookups: exact acronyms and identifiers, paraphrased conceptual questions, cross-document relationship queries, exact counts, multi-table joins, and strict business formulas.

When teams hit that wall, the default reaction is to swap embedding models, tweak chunk sizes, or stuff more instructions into the system prompt. Those adjustments help at the margins, but they cannot fix a structural mismatch: **no single retrieval strategy fits every class of question**.

In this article, we walk through how to close that gap with a **Multi-Strategy Agentic RAG** architecture that combines four complementary retrieval primitives—**Keyword Search (BM25)**, **Semantic Search (Vector kNN + RRF + Reranking)**, **Knowledge Graph Search (Dual-Level KG + PathRAG)**, and **Ontology-Guided SQL**—coordinated by an agentic **Knowledge Router** with explicit grading, review, citation verification, and self-correction loops.

> **Want to see this running in code?** This article focuses on architectural design and trade-offs rather than a line-by-line code walkthrough. Every pattern described here is backed by a working reference implementation in this repository—using arXiv CS research papers for unstructured and graph retrieval alongside the Pagila operational relational database for ontology-guided SQL. See [Explore the Reference Implementation](#explore-the-reference-implementation) at the end to run the stack locally or browse the source.

---

## Where Single-Strategy RAG Breaks Down

Across production deployments, the classic pipeline hits the same structural ceiling:

`embed query -> vector kNN top-N chunks -> stuff into LLM prompt -> generate`

Treating every user question as a single dense-similarity lookup leaves **four recurring retrieval gaps**:

### 1. The Lexical Precision Gap (Why Semantic Alone Misses Exact Signals)

Dense embeddings compress meaning into continuous geometry, which makes them surprisingly loose on exact tokens:

- *"What did paper `1706.03762` report for WMT 2014 EN-DE BLEU?"*
- *"Where do these papers compare `LoRA` against `QLoRA` or `RoPE`?"*

When a user asks for a specific identifier, acronym, author name, equation token, or rare technical term, semantic similarity often retrieves topically adjacent passages while ranking the exact match too low.

### 2. The Vocabulary Mismatch Gap (Why Keyword Alone Misses Meaning)

Pure lexical search flips the failure mode:

- *"How do modern sequence models handle long-range dependencies without recurrence?"*

A paper may discuss *scaled dot-product self-attention* and *positional encodings* without repeating the exact words in the user's question. Exact-term matching returns sparse or noisy results whenever user phrasing diverges from author terminology.

### 3. The Cross-Document Relational Gap (Why Flat Chunks Miss Global Structure)

Even strong hybrid chunk retrieval works best when the answer sits inside one or two self-contained passages. It struggles on thematic and multi-hop synthesis across a corpus:

- *"How do parameter-efficient fine-tuning methods connect to quantization techniques and evaluation benchmarks across these papers?"*

Flat top-k chunks rarely capture the chain of entities and relationships linking method A in one paper to benchmark B in another. Stuffing more isolated chunks into context burns tokens without exposing how concepts connect.

### 4. The Structured Analytics and Business-Rule Gap (Why Chunk Sampling Cannot Replace SQL)

Operational questions over normalized relational data fail categorically under text retrieval:

- **Exact aggregations and listings**: *"How many films have never been rented?"* or *"Which city has the most customers?"* — top-5 text fragments can only ever offer a tiny sample, never a `COUNT(*)` over the full table.
- **Derived business formulas**: *"Which customer has the highest outstanding balance?"* — balance is not a stored column; it is a company rule combining rental rates, overdue per-day late charges, and payments up to the effective timestamp.
- **Multi-table relational integrity**: *"How many physical copies are currently in stock at store 1?"* — requires null-safe anti-join logic across `inventory` and `rental`, not prose similarity.

Even naive Text-to-SQL over raw `CREATE TABLE` DDL breaks here: DDL tells an LLM *how data is stored*, not *what it means*, leading to invented joins, drifting formulas, and silent SQL traps.

---

## The Multi-Strategy Agentic RAG Architecture

Closing the RAG gap requires two shifts at once:

1. **Match each question class to the retrieval strategy built for it** instead of forcing everything through one vector index.
2. **Wrap retrieval in agentic control loops**—routing queries to the right specialist(s), grading evidence before generation, reviewing SQL before execution, and abstaining rather than hallucinating when grounding fails.

```mermaid
flowchart TB
    Q["User Query"] --> KR["Knowledge Router<br/>Classify Intent & Decompose Sub-Queries"]

    KR -->|"documents"| FS["Fusion Search Agent<br/>Keyword BM25 + Semantic kNN<br/>RRF Fusion + Rerank"]
    KR -->|"documents (parallel companion)"| GS["Graph Search Agent<br/>Dual-Level Entity/Relation kNN<br/>PG Table Graph + PathRAG"]
    KR -->|"database"| SQL["Text-to-SQL Agent<br/>YAML Schema Ontology<br/>Live DDL + SQL Review Gate"]

    FS -->|"grade, rewrite, validate citations"| SYN["Multi-Source Synthesis<br/>Deduplicate & Preserve Provenance"]
    GS -->|"drop abstained, validate grounding"| SYN
    SQL -->|"read-only guard, bounded retry"| SYN

    SYN --> ANS["Grounded, Auditable Answer"]
```

Each strategy plays a distinct role, backed by just **two stateful engines—OpenSearch and PostgreSQL**:

| Strategy | Primary Signal | Backing Store | Best For | Blind Spot Alone | Agentic Safeguard |
|---|---|---|---|---|---|
| **Keyword (BM25)** | Exact terms, stems, field boosts | OpenSearch (`arxiv-papers-chunks`) | Acronyms, arXiv IDs, exact names, rare tokens | Paraphrases and conceptual synonyms | Fused with vector kNN via RRF; graceful fallback when embeddings fail |
| **Semantic (Vector kNN) + RRF & Rerank** | Dense cosine similarity + cross-encoder relevance | OpenSearch HNSW + Jina Reranker | Conceptual explanations, paraphrases, passage QA | Exact tokens, cross-corpus synthesis, exact counts | Confidence threshold, LLM document grading, query rewrite, citation + grounding check |
| **Knowledge Graph (Dual-Level + PathRAG)** | Entity & relation kNN + multi-hop graph walks | OpenSearch KG indices + PostgreSQL (`kg_nodes`, `kg_edges`) | Thematic queries, cross-paper bridges, multi-hop entity relations | Fine-grained single-passage wording, exact tabular aggregates | Runs as parallel companion; abstained/failed KG output dropped during synthesis |
| **Ontology with SQL** | Versioned domain semantics + formal relational algebra | YAML Schema Ontology + PostgreSQL operational tables | Exact counts, rankings, multi-table joins, canonical business metrics | Unstructured prose, open-ended conceptual explanations | Table allowlist, live DDL introspection, SQL Review Gate, read-only guard, bounded retry loop |

---

## Strategy 1: Keyword Search (BM25)

Production retrieval starts with a deliberate rule: **keyword search first, vectors second, fusion on top**.

BM25 remains unmatched whenever exact lexical evidence matters—model names (`Qwen`, `FlashAttention-2`), benchmark codes (`MMLU`, `GSM8K`), paper IDs, or specific mathematical notation. It is also fast, interpretable, and resilient: if an external embedding provider times out or returns a 502, BM25 keeps search operational instead of turning a provider outage into a 500 error.

In this architecture, BM25 runs over a **single OpenSearch hybrid chunk index** (`arxiv-papers-chunks`) configured specifically for high-recall technical text:

- **Custom linguistic analysis (`text_analyzer`)**: Lowercases text, strips English stopwords, and applies **Snowball stemming** so morphological variants (`quantized`, `quantization`, `quantizing`) resolve cleanly, while keeping a separate `standard_analyzer` without stemming for proper names like authors.
- **Contextualized field boosting**: Each chunk stores both raw `chunk_text` and LLM-enriched `contextualized_text` (situating the passage within its parent paper and section). BM25 uses `multi_match` (`best_fields`) with explicit boost multipliers (`contextualized_text^4`, `chunk_text^2`) so context-anchored hits rank ahead of ambiguous fragments.
- **Controlled typo tolerance**: `fuzziness: "AUTO"` with `prefix_length: 2` absorbs minor spelling errors without sacrificing speed or matching unrelated terms.
- **Non-scoring exact filters**: Structured filters (`categories`, `ingestion_name` corpus partition) execute inside OpenSearch's `bool.filter` clause so they narrow scope cleanly without distorting relevance scores.

**Where BM25 stops**: Lexical matching still depends on term overlap. When a user describes an idea in different words than the source document, BM25 recall drops—which is where semantic search enters.

---

## Strategy 2: Semantic Search (Vector kNN), RRF Fusion, and Reranking

Semantic search closes the vocabulary gap by projecting both passages and queries into a shared dense embedding space, stored alongside the lexical fields as a `knn_vector` field in the **same OpenSearch index**.

Three implementation details matter in practice:

1. **Asymmetric embeddings**: Documents are embedded at index time as passages (`retrieval.passage`), while user questions are embedded at query time as queries (`retrieval.query`). Matching the task side of asymmetric models preserves query-to-passage geometry.
2. **HNSW approximate nearest neighbors**: OpenSearch indexes vectors with HNSW (`cosinesimil`, `ef_construction: 512`, `m: 16`), trading negligible recall loss for low-latency vector lookup with pre-filters (`categories`, `ingestion_name`).
3. **Rank fusion instead of fragile score averaging**: BM25 produces unbounded lexical scores; kNN produces bounded cosine similarities. Blending them with hand-tuned linear weights breaks across corpora and query lengths.

To fuse keyword and semantic search cleanly, OpenSearch executes both legs inside a native **`hybrid` query** (over-fetching `size * 2` candidates per leg) and combines them through a server-side **Reciprocal Rank Fusion (RRF)** search pipeline:

$$
\text{RRF}(d) = \sum_{l \in \{\text{BM25},\, \text{kNN}\}} \frac{1}{k + \text{rank}_l(d)} \quad (k = 60)
$$

Because RRF depends only on **rank position**, passages that score strongly on both exact terminology and conceptual similarity naturally rise to the top with zero manual weight tuning.

### Cross-Encoder Reranking and the Fusion Search Loop

Bi-encoder embeddings compress query and document independently—fast for retrieval, but blind to fine-grained token interactions between them. After RRF returns a candidate pool (over-fetched by `rerank_candidate_multiplier`), a **Jina cross-encoder reranker** scores each `(query, chunk_text)` pair jointly and returns the top-k passages. If the reranker is unavailable or fails, the service degrades gracefully to the RRF ranking rather than failing the request.

```mermaid
flowchart LR
    Q["Query"] --> RET["Retrieve Tool<br/>OpenSearch BM25 + kNN → RRF<br/>+ Jina Cross-Encoder Rerank"]
    RET --> CONF{"Retrieval Confidence<br/>above threshold?"}
    CONF -->|"no"| ABS["Abstain<br/>(insufficient evidence)"]
    CONF -->|"yes"| GRD{"LLM Grade<br/>Documents Relevant?"}
    GRD -->|"no & attempts left"| RW["Rewrite Query<br/>Structured Expansion"]
    RW --> RET
    GRD -->|"yes"| GEN["Generate Answer<br/>with arXiv Citations"]
    GEN --> VAL["Answer Validator<br/>Citation Check + Grounding Judge"]
    VAL --> OUT["Verified Answer<br/>or Structured Abstention"]
```

**Where Hybrid Chunk Search stops**: Even RRF + cross-encoder reranking operates over flat passages. When an answer requires connecting concepts scattered across many documents, we need a graph layer.

---

## Strategy 3: Knowledge Graph Search (Dual-Level KG and PathRAG)

Flat chunk search retrieves *passages*. Knowledge Graph (KG) search retrieves **structure**—entities, typed relationships, and multi-hop chains—while keeping raw chunks as grounding evidence for citations.

Inspired by **LightRAG** and **PathRAG**, the KG pipeline avoids embedding the raw user query directly against document chunks. Instead, it separates **index-time graph extraction** from **dual-level query-time traversal**:

```mermaid
flowchart TB
    subgraph indexTime["Index Time (Offline)"]
        CH["Hybrid Chunk Index<br/>arxiv-papers-chunks"] --> EXT["LLM Structured Extraction<br/>Entities + Directed Relations"]
        EXT --> PG[("PostgreSQL Table Graph<br/>kg_nodes · kg_edges · kg_chunk_extractions")]
        EXT --> EMB["Embed Entities & Relations"]
        EMB --> OSE["OpenSearch<br/>kg-entities (kNN)"]
        EMB --> OSR["OpenSearch<br/>kg-relations (kNN)"]
    end

    subgraph queryTime["Query Time (Graph Search Agent)"]
        UQ["User Query"] --> DK["LLM Dual-Keyword Extraction<br/>Low-Level (Entities) + High-Level (Themes)"]
        DK -->|"embed low-level"| OSE
        DK -->|"embed high-level"| OSR
        OSE -->|"seed entities"| PG
        OSR -->|"matched relations"| PG
        PG --> PATH["Optional PathRAG<br/>Bounded DFS (up to 3 hops) + Path Narration"]
        PATH --> PROV["Hydrate Evidence Chunks<br/>via source_chunk_keys"]
        PROV --> RER["Optional Cross-Encoder Rerank<br/>+ Token-Budgeted Context"]
    end
```

### How Dual-Level Retrieval and PathRAG Work Together

1. **Dual-level keyword decomposition**: An LLM splits the user's question into **low-level keywords** (specific entities, models, datasets) and **high-level keywords** (broader themes, interactions, relationships).
2. **Parallel entity and relation kNN**: Low-level keywords query the OpenSearch `kg-entities` vector index to anchor specific concepts; high-level keywords query `kg-relations` to capture thematic links across the corpus.
3. **PostgreSQL table-graph hydration**: Matched IDs hydrate merged nodes and directed edges from PostgreSQL (`kg_nodes`, `kg_edges`, partitioned by `ingestion_name`), with degree/weight ranking—delivering graph retrieval without operating a separate Neo4j cluster.
4. **PathRAG multi-hop path discovery**: When enabled, `PathDiscover` runs a bounded DFS (up to 3 hops) between entity seeds over a node-capped subgraph, scores candidate paths using edge-flow weight propagation, and narrates each path in plain prose (`Entity A -> edge (keywords) -> Entity B -> ...`) so the LLM can reason directly over multi-hop chains.
5. **Provenance-first grounding**: Every node and edge retains `source_chunk_keys` pointing back to the original hybrid index. After graph traversal, the retriever loads the backing chunks by key (optionally reranking them with a cross-encoder) and packs entities, relations, narrated paths, and chunk excerpts into a token-budgeted context.

**Where Knowledge Graph Search stops**: KG extraction summarizes unstructured text—it is built for conceptual connectivity, not exact `SUM()`, `COUNT(*)`, or auditable financial formulas over normalized operational tables.

---

## Strategy 4: Ontology with SQL (Minimal Modeling and Guarded Text-to-SQL)

For structured operational data, neither vector chunks nor extracted text graphs are the right engine. Relational databases already hold the exact ground truth—the challenge is that **LLMs lack an explicit world model of your schema**.

Raw `CREATE TABLE` DDL tells a model column names and types, not business semantics. Without an external semantic contract, LLMs invent join keys, drift on derived formulas from request to request, fall into `NOT IN` null traps, or touch internal tables they should never see.

### Minimal Modeling: The Versioned Schema Ontology

To externalize domain meaning outside the LLM, we model the relational database in a version-controlled YAML **Schema Ontology** inspired by **Minimal Modeling**, decomposing the domain into four primitives:

- **Nodes (Tables)** — curated business entities that simultaneously act as the **table allowlist** (blocking staging, audit, or sensitive tables).
- **Attributes (Columns)** — column semantics, units, value conventions, and an `embeddable` flag indicating whether vector search applies.
- **Edges (Directed Relationships)** — explicit foreign-key relationships paired with canonical working `JOIN` SQL so the model never guesses join paths.
- **Metrics (Canonical Business Formulas)** — version-controlled SQL definitions (including multi-CTE calculations) for derived domain rules like `customer_balance` or `inventory_in_stock`.

```mermaid
erDiagram
    ONTOLOGY_NODE {
        string id "Table name (allowlisted)"
        string description "Business meaning"
        string query "Canonical sample SELECT"
    }
    ONTOLOGY_ATTRIBUTE {
        string node_id "Parent table"
        string attribute "Column name"
        string description "Type & semantics"
        bool embeddable "Vector search flag"
    }
    ONTOLOGY_EDGE {
        string relation "Named relationship"
        string source_id "From table"
        string target_id "To table"
        string description "Join semantics"
        string query "Canonical JOIN SQL"
    }
    ONTOLOGY_METRIC {
        string id "Metric name (e.g. customer_balance)"
        string node_id "Primary table"
        string description "Exact business rule"
        string query "Canonical SQL / CTE"
        bool embeddable "Vector search flag"
    }

    ONTOLOGY_NODE ||--o{ ONTOLOGY_ATTRIBUTE : "has columns"
    ONTOLOGY_NODE ||--o{ ONTOLOGY_EDGE : "connects via"
    ONTOLOGY_NODE ||--o{ ONTOLOGY_METRIC : "defines analytics"
```

Here is an abbreviated excerpt from the repository's 15-table Pagila rental analytics ontology (`pagila-ontology.yaml`):

```yaml
nodes:
  - id: customer
    description: Rental store customer account and contact profile.
    query: SELECT customer_id, first_name, last_name, email, store_id FROM customer ORDER BY customer_id LIMIT 5

edges:
  - relation: rental_by_customer
    source_id: rental
    target_id: customer
    description: Customer who rented the item.
    query: SELECT src.customer_id, tgt.customer_id FROM rental src JOIN customer tgt ON src.customer_id = tgt.customer_id LIMIT 5

metrics:
  - id: customer_balance
    node_id: customer
    kind: sql
    description: >-
      Outstanding amount owed as of now: sum of rental rates plus overdue day
      charges from returned rentals minus total payments on or before the effective date.
    query: >-
      WITH as_of AS (SELECT NOW()::timestamptz AS effective_date),
      rental_fees AS (
        SELECT r.customer_id, COALESCE(SUM(f.rental_rate), 0) AS amount
        FROM rental r
        JOIN inventory i ON i.inventory_id = r.inventory_id
        JOIN film f ON f.film_id = i.film_id
        CROSS JOIN as_of a
        WHERE r.rental_date <= a.effective_date
        GROUP BY r.customer_id
      ),
      ...
    embeddable: false

attributes:
  - node_id: film
    attribute: description
    description: Plot synopsis describing the film's storyline and themes.
    embeddable: true
  - node_id: film
    attribute: rating
    description: MPAA content rating (G, PG, PG-13, R, NC-17).
    embeddable: false
```

The ontology is validated strictly at startup so broken contracts fail before serving traffic.

### Pairing Static Semantics with Live Introspection and a Guarded SQL State Machine

Static YAML alone can drift after migrations, while live DDL alone lacks business rules. Combining both gives a clean split: **the YAML ontology supplies business meaning and allowlisting**, while **live PostgreSQL introspection** fetches exact `CREATE TABLE` DDL and 3 current sample rows only for the tables relevant to the question.

Execution is encoded as a bounded LangGraph state machine rather than a one-shot prompt:

```mermaid
flowchart LR
    S(["Start"]) --> LT["List Allowlisted Tables<br/>(from ontology)"]
    LT --> RS["Select Relevant Tables"]
    RS --> RSc["Inspect Live Schema<br/>DDL + 3 sample rows"]
    RSc --> GQ["Generate SQL or Answer<br/>Structured reasoning + exclusive SQL or answer"]
    GQ --> DEC{"SQL query &<br/>loops under 5?"}
    DEC -->|"no"| E(["End: Exact Answer + Executed SQL"])
    DEC -->|"yes"| CQ["SQL Review Gate<br/>Second-pass join, null & formula audit"]
    CQ --> RQ["Guarded Read-Only Execution<br/>Blocks DDL/DML; SELECT/WITH only"]
    RQ -->|"rows or PostgreSQL error"| GQ
```

Every query passes through four safeguards: allowlisted table scoping, exclusive structured output (reasoning + either SQL or final answer), a **dedicated second-pass SQL Review Gate** that catches `NOT IN` null traps, grouping errors, and join drift, and a strict **read-only execution guard** rejecting any DDL/DML keyword (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `TRUNCATE`, `GRANT`, `REVOKE`). If PostgreSQL returns an error, the message loops back to generation within a hard 5-iteration budget.

---

## Closing the Gap: Agentic Routing, Verification, and Self-Correction

Having four strong retrieval engines is only half the story. What actually closes the production RAG gap is the **agentic orchestration and verification layer** deciding *which* strategies to invoke, *whether* retrieved evidence is trustworthy, and *when* to retry or abstain.

### 1. Multi-Source Routing and Parallel Fan-Out (`knowledgerouter`)

The **Knowledge Router** sits in front of the specialist agents and operates in three phases:

1. **Intent classification and sub-question decomposition**: Using fast predicate routing (with a structured-output LLM fallback), the router classifies whether a query requires `documents`, `database`, or **both**—producing targeted sub-questions tailored to each backend.
2. **Parallel fan-out with automatic KG companionship**:
   - Requests targeting `database` route to the **Ontology + SQL agent** (`texttosql`).
   - Requests targeting `documents` route to the **Fusion Search agent** (`fusionsearch`, running BM25 + kNN + RRF + rerank) **and automatically fan out in parallel to the Graph Search agent** (`graphsearch`, running dual-level KG + PathRAG) whenever the KG service is enabled.
   - Hybrid questions execute all relevant specialists concurrently via LangGraph `Send` fan-out.
3. **Resilient filtering and deduplicated synthesis**: Before synthesizing the final answer, the router filters out abstained or failed KG companion outputs whenever another source succeeded (`filter_results_for_synthesis`). The synthesis prompt then leads with the direct answer, preserves arXiv citations and exact database figures, and deduplicates overlap between passage search and graph context so KG contributes unique relational bridges rather than repeating prose.

### 2. Per-Path Agentic Verification (Abstain Instead of Hallucinate)

Each specialist graph enforces its own domain-appropriate verification gate before returning an answer:

- **Unstructured & KG paths (`fusionsearch` and `graphsearch`)**:
  - *Retrieval confidence gate*: If zero confident hits pass the score threshold, the agent abstains immediately instead of prompting the LLM on noise.
  - *LLM relevance grading + query rewriting*: A grader judges whether retrieved context actually answers the question; if not, a structured rewriter expands the query and retries up to the configured attempt cap.
  - *Post-generation `AnswerValidator`*: Verifies every `[Source: <arxiv_id>]` citation strictly against the retrieved source set and runs a grounding judge—replacing unsupported drafts with a structured abstention message rather than letting fabricated citations reach users.
- **Structured SQL path (`texttosql`)**:
  - *Ontology grounding + SQL Review Gate + read-only guard + bounded 5-loop recovery*: Ensures every numeric answer is backed by exact PostgreSQL rows and exposes the exact executed SQL in metadata for auditability.

---

## How It Works in Practice

Let's trace four concrete questions through the full system to see how each strategy—and the router combining them—closes a specific RAG gap.

### Walkthrough A: Hybrid Keyword and Semantic Search on Research Papers

**User question:** *"How does FlashAttention reduce HBM memory reads during scaled dot-product attention without approximating the attention matrix?"*

1. **Routing**: The Knowledge Router routes the question to `documents` (`fusionsearch`, plus `graphsearch` if KG is enabled).
2. **Lexical + Semantic Retrieval**: Inside OpenSearch's single `arxiv-papers-chunks` index, the BM25 leg locks onto exact tokens (`FlashAttention`, `HBM`) boosted on `contextualized_text^4` and `chunk_text^2`, while the HNSW kNN leg retrieves semantically related passages discussing IO-aware tiling and online softmax recomputation.
3. **RRF Fusion & Cross-Encoder Reranking**: OpenSearch fuses both ranked lists natively via RRF (`k=60`), over-fetches candidates, and passes them to the Jina cross-encoder reranker to promote the passages that directly explain tiling and recomputation.
4. **Grading & Validation**: Confidence exceeds the threshold, the LLM grader confirms relevance, the generator writes a cited explanation, and `AnswerValidator` verifies every `[Source: <arxiv_id>]` tag against the retrieved chunks before returning.

### Walkthrough B: Knowledge Graph and PathRAG for Cross-Paper Synthesis

**User question:** *"How do low-rank adaptation methods connect to quantization schemes and memory efficiency benchmarks across the indexed papers?"*

1. **Dual-Level Keyword Extraction**: Rather than embedding the full question against flat chunks, the KG retriever extracts low-level entity keywords (`LoRA`, `QLoRA`, `NF4`, `memory efficiency`) and high-level thematic keywords (`parameter-efficient fine-tuning`, `quantization trade-offs`, `benchmark evaluation`).
2. **Entity + Relation kNN & Postgres Hydration**: OpenSearch `kg-entities` and `kg-relations` return seed entity IDs and thematic edges, which hydrate merged descriptions and weights from PostgreSQL `kg_nodes` and `kg_edges`.
3. **PathRAG Multi-Hop Narration**: `PathDiscover` walks bounded paths (up to 3 hops) linking adaptation methods to quantization techniques and reported benchmarks, ranking routes via edge-flow propagation and rendering concise path narratives.
4. **Provenance Chunk Grounding**: The retriever resolves `source_chunk_keys` from the hydrated nodes, edges, and paths to pull the exact underlying paper chunks from OpenSearch, reranks them, and hands the combined graph + chunk context to generation and citation validation.

### Walkthrough C: Ontology-Guided SQL for Exact Metrics and Null-Safe Joins

**User question:** *"Which customer has the highest outstanding balance, and how many physical copies are currently available in stock at store 1?"*

1. **Routing & Allowlisted Table Discovery**: The Knowledge Router routes to `database` (`texttosql`). Table discovery exposes only the 15 allowlisted Pagila tables declared as `nodes` in `pagila-ontology.yaml`.
2. **Ontology Metric Match & Live Schema Inspection**: Instead of inventing a balance formula or writing a fragile `NOT IN` subquery, the agent matches the canonical `customer_balance` (multi-CTE rental fees + overdue daily charges − payments) and `inventory_in_stock` metrics from the YAML ontology, then inspects live DDL + 3 sample rows for `customer`, `rental`, `inventory`, `film`, and `payment`.
3. **SQL Generation & Review Gate**: For the availability check, the second-pass **SQL Review Gate** verifies that nullable `return_date` semantics use a null-safe anti-join (`NOT EXISTS`) rather than `NOT IN`:
   ```sql
   SELECT COUNT(*) AS available_copies
   FROM inventory i
   WHERE i.store_id = 1
     AND NOT EXISTS (
       SELECT 1
       FROM rental r
       WHERE r.inventory_id = i.inventory_id
         AND r.return_date IS NULL
     )
   ```
   And for customer balance, it verifies `LEFT JOIN` + `COALESCE` across the `rental_fees`, `late_fees`, and `payments` CTEs so customers with zero late fees or zero payments are never dropped.
4. **Guarded Execution & Audit**: The read-only guard confirms `SELECT`/`WITH` compliance, PostgreSQL returns the exact rows, and the response includes the exact numbers alongside the executed SQL queries.

### Walkthrough D: Multi-Source Routing and Synthesis on a Hybrid Query

**User question:** *"What is the total payment revenue for store 1, and explain how retrieval-augmented generation papers handle citation grounding?"*

1. **Decomposition**: The Knowledge Router detects hybrid intent and emits two targeted sub-questions:
   - `database`: *"What is the total payment revenue for store 1?"*
   - `documents`: *"Explain how retrieval-augmented generation papers handle citation grounding"*
2. **Parallel Fan-Out**: LangGraph dispatches `texttosql`, `fusionsearch`, and (when KG is enabled) `graphsearch` concurrently:
   - `texttosql` joins `payment -> staff -> store` using the ontology's canonical edges and returns the exact PostgreSQL revenue aggregate plus executed SQL.
   - `fusionsearch` retrieves and reranks relevant arXiv passages via BM25 + kNN + RRF and validates citations.
   - `graphsearch` supplies cross-paper entity/relation context on grounding evaluation frameworks; if KG abstains due to sparse graph coverage, `filter_results_for_synthesis` cleanly drops it without degrading the response.
3. **Unified Synthesis**: The synthesis node merges the exact store revenue with the cited research explanation, deduplicating document/graph overlap and presenting one coherent, verifiable answer.

---

## Pragmatic Trade-Offs and Value

A common hesitation with multi-strategy RAG is infrastructure sprawl—the assumption that combining keyword search, vectors, knowledge graphs, and semantic SQL requires four separate databases.

In practice, **all four strategies in this architecture run on just two operational stores: OpenSearch and PostgreSQL.**

| Capability | Heavyweight Alternative | Pragmatic Design Used Here | Operational Benefit |
|---|---|---|---|
| **Keyword + Semantic Search** | Separate Elasticsearch + standalone Vector DB (Pinecone/Qdrant) | Single OpenSearch index (`arxiv-papers-chunks`) + native RRF pipeline | One write path, unified metadata filtering, no cross-store ID sync |
| **Knowledge Graph (LightRAG + PathRAG)** | Dedicated Neo4j / Memgraph cluster | PostgreSQL table graph (`kg_nodes`, `kg_edges`) + OpenSearch entity/relation kNN indices | Reuses existing Postgres + OpenSearch; provenance links directly to chunk keys |
| **Schema Semantics & Relational Analytics** | Separate graph DB or BI semantic server | PostgreSQL operational tables + version-controlled YAML Schema Ontology | Zero data duplication or ETL lag; native SQL (`WITH`, exact `DECIMAL` math) |

That consolidation yields four durable engineering advantages:

- **Deterministic fixability**: When retrieval misses an acronym, tune the BM25 analyzer or field boost; when cross-paper synthesis misses a link, improve KG extraction or PathRAG hops; when a business metric drifts, edit one `metric` or `edge` in version-controlled YAML. Fixes live in explicit contracts and retrieval primitives rather than brittle prompt rewrites.
- **Graceful degradation**: Embedding outages fall back to BM25; reranker failures fall back to RRF ordering; KG abstentions are dropped automatically when passage search succeeds.
- **Bounded cost and latency**: Over-fetch multipliers, KG token budgets, DFS hop caps (`<= 3`), retrieval attempt limits, and the 5-loop SQL budget keep tail latency predictable.
- **End-to-end auditability**: Unstructured claims carry verified arXiv citations; structured numbers carry the exact read-only SQL executed against PostgreSQL.

---

## Conclusion

Classic vector RAG proved that pairing LLMs with external retrieval unlocks real value. Production deployments proved that **similarity over flat chunks is only one slice of understanding**.

Closing the Agentic RAG gap is not about waiting for a single magical embedding model or writing a longer system prompt. It comes from combining four specialized retrieval primitives—each covering the blind spots of the others—under disciplined agentic control:

- **Keyword Search (BM25)** for lexical precision, exact identifiers, and resilient fallback,
- **Semantic Search (Vector kNN) + RRF + Cross-Encoder Reranking** for conceptual recall and joint relevance scoring,
- **Knowledge Graph Search (Dual-Level KG + PathRAG)** for thematic, multi-hop cross-document synthesis grounded in chunk provenance, and
- **Ontology-Guided SQL (Minimal Modeling + Guarded Text-to-SQL)** for exact aggregations, canonical business metrics, and verifiable relational reasoning—

all orchestrated by a **Knowledge Router** that decomposes questions, fans out in parallel, grades and validates every answer, and prefers honest abstention over confident hallucination.

---

## Explore the Reference Implementation

If you want to inspect how these four search strategies, the Knowledge Router, and the validation loops translate into production code—or run the full stack locally with Docker—explore the reference implementation in this repository:

- **[Project Overview & Quick Start](https://github.com/apssouza22/production-rag/blob/main/README.md)** — launch PostgreSQL, OpenSearch, and the FastAPI + LangGraph stack locally.
- **[Architecture Deep Dive](https://github.com/apssouza22/production-rag/blob/main/docs/ARTICLE.md)** — end-to-end walkthrough of ingestion, retrieval, agents, observability, and fault tolerance.
- **[Hybrid Search & OpenSearch Design](https://github.com/apssouza22/production-rag/blob/main/docs/opensearch-search.md)** — implementation details for BM25 analyzers, HNSW kNN vectors, native RRF (`k=60`), and reranking.
- **[Dual-Level Knowledge Graph & PathRAG](https://github.com/apssouza22/production-rag/blob/main/docs/knowledge-graph.md)** — offline entity/relation extraction, PostgreSQL table graph, OpenSearch KG indices, and PathRAG multi-hop discovery.
- **[Onboarding & Project Layout](https://github.com/apssouza22/production-rag/blob/main/docs/onboarding.md)** — directory structure, service endpoints, and where the ontology YAML, router, and specialist agents live.
- **[Evaluation Framework](https://github.com/apssouza22/production-rag/blob/main/docs/evals.md)** — how retrieval recall, answer grounding, and Text-to-SQL execution accuracy are benchmarked continuously.
