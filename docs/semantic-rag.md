# Semantic RAG: How to Teach AI to Understand, Not Just Generate

## Contents

- [Where Classic RAG Fails](#where-classic-rag-fails)
- [Limitation of Language Models: No World Model](#limitation-of-language-models-no-world-model)
- [Our Hypothesis](#our-hypothesis)
- [Our Approach: Semantic RAG](#our-approach-semantic-rag)
- [Domain Example: Combining Structured Operations and Research Literature](#domain-example-combining-structured-operations-and-research-literature)
- [What We Use to Build the Knowledge Base](#what-we-use-to-build-the-knowledge-base)
    - [Data](#data)
    - [Data Model: Schema Ontology and Provenance Graph](#data-model-schema-ontology-and-provenance-graph)
- [Tools: How the Assistant Retrieves Data](#tools-how-the-assistant-retrieves-data)
- [Playbook: How the Assistant Reasons and Chooses Tools](#playbook-how-the-assistant-reasons-and-chooses-tools)
- [How It Works in Practice](#how-it-works-in-practice)
    - [Walkthrough A: A Multi-Table Structured Analytics Question](#walkthrough-a-a-multi-table-structured-analytics-question)
    - [Walkthrough B: A Research Question with Confidence Verification](#walkthrough-b-a-research-question-with-confidence-verification)
    - [Walkthrough C: A Hybrid Question Spanning Both Sources](#walkthrough-c-a-hybrid-question-spanning-both-sources)
- [What Matters Here](#what-matters-here)
- [Architecture in Practice](#architecture-in-practice)
    - [Relational SQL and Table Graphs vs. Dedicated Graph Databases](#relational-sql-and-table-graphs-vs-dedicated-graph-databases)
    - [Memory, Latency, and Performance Considerations](#memory-latency-and-performance-considerations)
    - [Limitations and Trade-offs](#limitations-and-trade-offs)
- [Overall System Workflow](#overall-system-workflow)
- [How to Check Assistant Answer Quality](#how-to-check-assistant-answer-quality)
- [Value of the Approach](#value-of-the-approach)
- [Conclusion](#conclusion)
- [Explore the Reference Implementation](#explore-the-reference-implementation)

---

One of the most common tasks for an AI agent is answering questions across an organization's knowledge: technical papers, operational databases, support wikis, and domain catalogs.

Today, that capability is almost always built with Retrieval-Augmented Generation (RAG). The recipe looks deceptively simple: chunk documents, embed them into a vector store, fetch the top-N passages for a user query, and ask a language model to write an answer.

It demos beautifully. Then real users show up and ask questions that expose how fragile that straight-line pipeline actually is.

In this article, we walk through where classic RAG breaks down, why the root cause is the lack of an explicit domain model, and how to design a **Semantic RAG** architecture that combines a curated schema ontology, guarded SQL execution, hybrid lexical-plus-vector retrieval with multi-layer verification, and an optional graph search agent backed by a dual-level knowledge graph with multi-hop path discovery.

> **Want to see this running in code?** This article focuses on the architectural approach and design trade-offs rather than code walkthroughs. Every pattern described here is backed by a working reference implementation in this repository—see [Explore the Reference Implementation](#explore-the-reference-implementation) at the end to run the stack locally or browse the source.

---

## Where Classic RAG Fails

Across production AI deployments—whether in commerce, analytics, compliance, or scientific research—the classic pipeline hits the same wall:

`vector search -> take top-N chunks -> stuff into LLM prompt -> generate`

This pipeline treats every question as a text-similarity problem and ignores the underlying structure of the data. Three classes of queries fail reliably.

### 1. Queries like "How many?" and "Show all"

Consider straightforward operational questions:

- *"How many films are in the Comedy category?"*
- *"How many rentals have not been returned yet?"*
- *"Which store generated the highest total payment revenue?"*

In a relational database, these are exact aggregations over foreign keys and predicates (`COUNT(*)`, `SUM(amount)`, `return_date IS NULL`). A classic RAG assistant instead retrieves top-5 or top-10 text fragments, sees only a tiny sample of records, and either guesses a count or returns an incomplete list. The user asked for an exact aggregate; vector search can only ever offer a sample.

### 2. When you need a precise fact or business formula, not a guess

Some questions have zero tolerance for "close enough":

- *"What is customer 148's outstanding balance?"* — this is not a stored column; it is a domain rule combining rental rates, per-day late fees on overdue returns, and all payments made up to the effective date.
- *"Which paper actually made this benchmark claim?"* — confusing two similarly worded papers or fabricating a citation destroys user trust.

Pure semantic similarity produces answers that *read* confidently even when the numbers are approximated or the cited source never appeared in retrieval.

### 3. Relational and multi-hop domain questions

Consider questions whose answers live in *relationships* across entities rather than inside a single paragraph:

- *"Which actor appears in the most films, and how many?"* (requires traversing `actor -> film_actor -> film` with grouping and tie-breaking).
- *"How does scaled dot-product attention connect to training efficiency across these research papers?"* (spans concepts and relationships scattered across multiple sections and documents).

Naive RAG matches surface vocabulary. It does not understand join paths, business definitions, or multi-hop entity relationships.

---

## Limitation of Language Models: No World Model

All three failure modes trace back to one reality: language models do not possess an explicit, queryable world model of your domain.

To an LLM, facts, business formulas, and table relationships are statistical patterns compressed into weights. Without external structure, the model predicts plausible continuations rather than executing formal logic. In practice, that surfaces as:

- **Invented joins or columns** when translating questions into database queries.
- **Inconsistent business formulas**—improvising how derived metrics like "customer balance" are calculated on every request, such as including late fees on one run and omitting them on the next.
- **Hallucination laundering**—wrapping weakly related passages in polished prose and convincing citation formatting.
- **Inability to know when to stop**—answering off-topic or unsupported questions from whatever chunks happened to rank highest.

For systems where accuracy and auditability matter, asking the LLM to *be* the knowledge store and domain ontologist is the wrong division of labor.

---

## Our Hypothesis

We start from a simple architectural principle: **the domain model should be authored explicitly and stored outside the LLM.**

The LLM stops acting as a fuzzy memory bank and becomes an **orchestrator and translator**—understanding user intent, selecting the right retrieval channel, translating questions into formal queries against an explicit schema, and verifying that every claim is grounded before responding.

Concretely, instead of relying on a single vector search step, we:

1. **Externalize domain structure**—defining tables, relationships, canonical business metrics, and document hierarchies outside the model.
2. **Equip the assistant with specialized retrieval tools**—hybrid lexical+vector search with cross-encoder reranking, live schema introspection paired with read-only SQL execution, and an optional entity/relation knowledge graph.
3. **Encode reasoning playbooks as state machines**—explicit routing, confidence gates, SQL review loops, citation checks, and abstention policies so the assistant knows *how* to combine tools and *when* to refuse.

---

## Our Approach: Semantic RAG

```mermaid
flowchart LR
    subgraph classic["Classic RAG"]
        CQ["User Query"] --> CV["Vector Search<br/>top-N chunks"]
        CV --> CL["LLM Prompt"]
        CL --> CA["Unverified Answer"]
    end

    subgraph semantic["Semantic RAG"]
        SQ["User Query"] --> RT["Knowledge Router<br/>classify & decompose"]
        RT -->|"structured / aggregate"| SQL["Text-to-SQL Agent<br/>Schema Ontology + SQL Review"]
        RT -->|"conceptual / literature"| DOC["Agentic Document RAG<br/>Hybrid RRF + Rerank + Verification"]
        RT -.->|"parallel companion (if KG enabled)"| KG["Graph Search Agent<br/>Dual-Level KG + PathRAG + Verification"]
        SQL --> SYN["Synthesize & Cite"]
        DOC --> SYN
        KG -.-> SYN
        SYN --> SA["Grounded, Verifiable Answer<br/>(or Honest Abstention)"]
    end
```

When a question arrives, the system does not blindly embed it and grab five chunks. Instead:

1. A **Knowledge Router** evaluates which knowledge sources are needed—structured database, unstructured documents, or both—and dispatches targeted sub-questions in parallel. Whenever the document channel is selected and the knowledge graph is enabled, it automatically fans out a **Graph Search Agent** in parallel as a structural companion.
2. Questions requiring counts, listings, filters, joins, or business metrics run through a **Text-to-SQL agent** grounded in a version-controlled **Schema Ontology** plus live schema introspection and a dedicated SQL review step.
3. Questions requiring explanations, methodologies, or findings run through an **Agentic Document RAG** state machine using **hybrid search (BM25 + vector + RRF)**, **cross-encoder reranking**, **document grading**, and a shared **three-layer confidence, strict document-ID citation, and grounding verification** pipeline.
4. For thematic or cross-passage conceptual exploration, a dedicated **Graph Search Agent** (available standalone or as a Knowledge Router companion) routes through an optional **Dual-Level Knowledge Graph** (with **PathRAG** multi-hop narration), loads provenance-linked evidence chunks, and applies the same guardrail, grading, and post-generation verification pipeline.

Every output is traceable back to its exact evidence: the executed SQL statements and row counts on the structured path, or verified document-ID citations (e.g., `[Source: <document ID>]`), source metadata, and relevance scores on the document and graph paths.

---

## Domain Example: Combining Structured Operations and Research Literature

To make this concrete, consider an illustrative domain combining two distinct knowledge surfaces:

1. **Structured Operational Database (DVD Rental Analytics)**
   A normalized relational database (such as the classic 15-table Pagila rental schema) tracking films, actors, categories, languages, physical store inventories, retail stores, staff, customers, addresses, cities, countries, rental checkouts/returns, and partitioned payments.
    - *Typical questions:*
        - *"How many films have never been rented?"*
        - *"What is the total payment revenue for store 1?"*
        - *"Which customer has the highest outstanding balance?"*

2. **Unstructured Research Corpus (e.g., AI Research Papers)**
   Academic PDFs parsed into hierarchical sections, stored with structured metadata in PostgreSQL, and indexed as searchable chunks in OpenSearch.
    - *Typical questions:*
        - *"How does multi-head attention work in the Transformer architecture?"*
        - *"What trade-offs do papers report between rerankers and bi-encoders?"*

3. **Hybrid Multi-Source Questions**
   Questions that combine quantitative database facts with conceptual explanations—requiring parallel execution across both agents and a single synthesized response.

---

## What We Use to Build the Knowledge Base

### Data

Rather than flattening everything into text blobs, each type of data lives in the representation that preserves its semantics:

| Layer | Storage | What It Holds | Role |
|---|---|---|---|
| **Relational business data** | PostgreSQL | Normalized operational tables (e.g., `film`, `actor`, `inventory`, `rental`, `payment`, `customer`, `store`) | Exact filters, joins, counts, revenue and balance calculations |
| **Document metadata & parsed text** | PostgreSQL | Document metadata (canonical ID, title, authors, categories, dates) + parsed Markdown sections | Durable source of truth and idempotent upserts |
| **Hybrid chunk index** | OpenSearch | Structure-aware child chunks with raw text, optional contextualized text, section breadcrumbs, and dense HNSW vectors | Fast lexical (BM25) + semantic (kNN) retrieval fused via RRF |
| **Schema ontology** | Versioned YAML | Curated `nodes`, `edges`, `metrics`, and `attributes` | Authoritative semantic contract for the SQL agent |
| **Dual-level knowledge graph** *(optional)* | PostgreSQL + OpenSearch | Relational table graph (entity nodes, relation edges, and extraction provenance) + separate entity and relation kNN indices | Thematic/entity routing and 1–3 hop path narration with chunk provenance |

### Data Model: Schema Ontology and Provenance Graph

To teach the assistant *how the domain works*, we separate structural meaning from raw storage using a modeling pattern inspired by **Minimal Modeling**—decomposing the relational domain into **Nodes** (anchors/tables), **Attributes** (columns), **Edges** (directed relationships), and **Metrics** (canonical business formulas).

```mermaid
erDiagram
    ONTOLOGY_NODE {
        string id "Table name (e.g. customer)"
        string description "Business meaning"
        string query "Canonical sample SELECT"
    }
    ONTOLOGY_ATTRIBUTE {
        string node_id "Parent table"
        string attribute "Column name"
        string description "Type & semantics"
        bool embeddable "Semantic search flag"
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
        string query "Full canonical SQL / CTE"
        bool embeddable "Semantic search flag"
    }

    ONTOLOGY_NODE ||--o{ ONTOLOGY_ATTRIBUTE : "has columns"
    ONTOLOGY_NODE ||--o{ ONTOLOGY_EDGE : "connects via"
    ONTOLOGY_NODE ||--o{ ONTOLOGY_METRIC : "defines analytics"
```

Every object carries service metadata designed specifically for LLM reasoning:

- **`description`** — concise business semantics telling the model *when* and *why* to use a table, edge, or metric.
- **`query` (few-shot SQL pattern)** — a working PostgreSQL query or `JOIN` template that acts as an in-context example, sharply reducing syntax and join-key errors.
- **`embeddable` (`true`/`false`)** — indicates whether vector search is available for the field.

Static sample rows are deliberately omitted from ontology nodes: a live schema-inspection tool fetches current DDL and a few sample rows per selected table at query time, avoiding stale snapshots and redundant prompt tokens.

Here is an abbreviated excerpt showing how a rental-domain ontology can encode a table, a relationship, a column attribute, and a multi-CTE business metric:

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
    attribute: rating
    description: MPAA content rating (G, PG, PG-13, R, NC-17).
    embeddable: false
  - node_id: film
    attribute: rental_rate
    description: Rental rate; Decimal amount.
    embeddable: false
```

At startup, the ontology is validated against a strict schema, formatted into the SQL agent's system instructions as the **sole authoritative source** of relationships and metrics, and used to drive **table allowlisting** so the agent can only query curated tables.

On the **unstructured document side**, representation matters just as much:

- **Structure-aware hierarchical chunking**: Documents are split at section boundaries (targeting ~600 words with 100-word overlap when a section exceeds 800 words) rather than arbitrary character offsets. Every child chunk retains a section breadcrumb (e.g., `Methods > Training`) and a prepended document title + abstract header so no fragment loses its identity. Duplicate-abstract sections (>80% word overlap) and boilerplate metadata blocks are stripped before indexing.
- **Two-field contextual retrieval (optional)**: When enabled at index time, an LLM situates each chunk within the full document to build a contextualized retrieval field while preserving the untouched raw chunk text. **Retrieval** searches the contextualized field (both BM25 and embeddings benefit from missing proper nouns), while **reranking and answer generation** read raw chunk text so the model never cites machine-written preambles as source facts.
- **Graph provenance (optional)**: When the Dual-Level Knowledge Graph is enabled, an index-time extraction pass populates relational entity and relation tables in PostgreSQL, storing chunk provenance keys (`{document_id}:{chunk_index}`) on every node and edge so every graph hit resolves back to verifiable raw passages.

---

## Tools: How the Assistant Retrieves Data

Once the knowledge base and domain model are in place, the assistant interacts with data through three specialized retrieval capabilities.

### 1. Hybrid Lexical + Vector Search with Cross-Encoder Reranking

Document retrieval treats keyword search and vector search as **equal peers** inside a single OpenSearch index:

- **Provider-agnostic embeddings with local caching**: Embedding generation sits behind a thin provider abstraction so models can be swapped without touching retrieval logic—for example, pairing dense OpenAI embeddings with a local disk cache for repeated passage and query lookups, or switching to asymmetric retrieval encoders (such as Jina AI's separate passage and query encoding modes).
- **Leg A — Boosted BM25**: Matches across weighted text fields—giving highest weight to contextualized chunk text (`4×`), followed by raw chunk text (`2×`), document title (`2×`), and abstract (`1×`)—with automatic fuzziness and a 2-character prefix guard (handling typos without confusing short acronyms). Text fields use snowball stemming and stopword removal; author names use a plain analyzer so surnames are never mangled.
- **Leg B — HNSW kNN Vector Search**: Cosine similarity over dense embeddings (e.g., 1024-d vectors with HNSW graph parameters tuned for recall).
- **Reciprocal Rank Fusion (RRF)**: Both legs over-fetch (`2 × K`) and are fused inside OpenSearch using rank position rather than incompatible raw scores:

  $$\text{RRF}(d) = \sum_{l} \frac{1}{k + \text{rank}_l(d)}, \quad k = 60$$
- **Cross-Encoder Reranking**: A cross-encoder reranker jointly reads the query and the raw chunk text of the top `2 × K` candidates to produce the final top-K ordering.

Every external dependency degrades gracefully: if embeddings fail, search falls back to BM25-only; if reranking fails, the RRF ordering is preserved.

### 2. Live Schema Introspection + Guarded Read-Only SQL

For structured queries, the database agent uses three scoped tools over PostgreSQL:

- **Table discovery** — lists the allowlisted tables from the live database.
- **Live schema inspection** — fetches exact DDL column types and a few sample rows per selected table.
- **Guarded read-only SQL execution** — executes SQL through a strict read-only guard that rejects empty queries, blocks all DDL/DML keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `TRUNCATE`, `GRANT`, `REVOKE`), and enforces that statements begin with `SELECT` or `WITH`.

Why combine the YAML ontology with live introspection? Because they answer different questions: **the ontology supplies meaning** (canonical joins, business metrics, approved scope), while **introspection supplies ground truth** (exact column names, types, and 3 live sample rows per table so the model sees current value formatting without duplicating static example rows in YAML).

### 3. Dual-Level Knowledge Graph & PathRAG Retrieval *(Optional Channel)*

For thematic or multi-hop queries across documents, an optional LightRAG-inspired retrieval service bypasses raw query-to-chunk similarity:

```mermaid
flowchart LR
    Q["User Query"] --> KW["Dual Keyword Split<br/>(LLM structured)"]
    KW -->|"low-level<br/>(specific entities)"| KE["Entity Vector Index<br/>(kNN search)"]
    KW -->|"high-level<br/>(broad themes)"| KR["Relation Vector Index<br/>(kNN search)"]
    KE --> PG[("PostgreSQL Table Graph<br/>Entity Nodes + Relation Edges")]
    KR --> PG
    PG --> PR{"PathRAG<br/>enabled?"}
    PR -->|"yes (>= 2 seeds)"| DFS["Bounded Subgraph DFS<br/><= 3 hops, edge-flow rank"]
    PR -->|"no"| PROV["Collect Chunk Provenance Keys"]
    DFS --> PROV
    PROV --> CH["Fetch Evidence Chunks<br/>from Hybrid Index"]
    CH --> RR["Cross-Encoder Rerank<br/>(full query vs raw chunk text)"]
    RR --> CTX["Token-Budgeted Context<br/>Entities + Relations + Paths + Chunks"]
```

1. An LLM splits the user query into **low-level keywords** (specific entities, methods, metrics) and **high-level keywords** (broad themes and concepts).
2. Low-level keywords search the **entity vector index** and hydrate matching entity records ranked by graph degree; high-level keywords search the **relation vector index** and hydrate matching relation records ranked by edge weight.
3. When **PathRAG** is enabled and at least two entity seeds are retrieved, the system loads a bounded incident-edge subgraph from PostgreSQL (capped at 500 edges and 100 nodes), runs depth-first search up to **3 hops** between seed pairs, scores paths with edge-flow weighting, and narrates each path into structured prose.
4. All provenance chunk keys are resolved against the hybrid chunk index, optionally reranked with the cross-encoder against the full user query, and assembled under explicit token budgets (separate caps for entities, relations, paths, and total context).
5. Inside the **Graph Search agent**, the graph-retrieval tool wraps this service, filters evidence chunks below a relevance floor (e.g., `0.25`), computes the same weighted confidence score (`0.7 * top1 + 0.3 * mean(top3)`), and returns both the token-budgeted context and structured entity, relation, and path payloads.

---

## Playbook: How the Assistant Reasons and Chooses Tools

Tools alone are not enough—the assistant needs explicit reasoning playbooks encoded as **state machines** (such as directed agent workflows) rather than a single prompt hoping for the best.

### Playbook 1: Multi-Source Knowledge Router

```mermaid
flowchart TD
    Q["User Query"] --> CL["Classify Query<br/>Decision predicates (threshold 0.5)<br/>fallback: structured output"]
    CL -->|"Documents"| DOC["Agentic Document RAG"]
    CL -.->|"Graph (parallel companion<br/>when Documents routed & KG enabled)"| KG["Graph Search Agent"]
    CL -->|"Database"| DB["Text-to-SQL Agent"]
    DOC --> FIL["Filter Companion Output<br/>Drop abstained/failed graph result<br/>when other sources succeeded"]
    KG -.-> FIL
    DB --> FIL
    FIL --> SYN{"Usable sources?"}
    SYN -->|"1 source"| RET["Return verbatim<br/>(skip synthesis LLM call)"]
    SYN -->|"2+ sources"| LLM["Synthesize Results<br/>Merge & deduplicate overlap"]
    LLM --> OUT["Final Answer"]
    RET --> OUT
```

- **Classification**: Evaluates independent binary predicates for the unstructured document and structured database channels via a lightweight decision model (threshold `0.5`), falling back to structured-output chat classification that also rewrites source-specific sub-questions. If neither threshold triggers, it defaults safely to document retrieval.
- **Parallel Fan-Out with Graph Companion**: Dispatches active branches concurrently so multi-source queries do not pay sequential latency. Whenever document retrieval is selected and the knowledge graph is enabled, the router automatically launches the Graph Search agent in parallel so structural KG insights run alongside hybrid chunk retrieval with zero extra sequential hop.
- **Fault-Isolated Companion Filtering & Synthesis**: Before synthesis, a filtering step drops an abstained or failed graph-companion result whenever another source succeeded—ensuring the optional graph branch can enrich answers without ever degrading a healthy document or SQL response. If only one usable source remains, its answer is returned verbatim without an extra LLM call; otherwise a synthesis step merges **Documents** (primary prose), **Graph** (deduplicated entities, multi-hop paths, and cross-document bridges), and **Database** (exact structured metrics) while preserving verified document-ID citations.

### Playbook 2: Text-to-SQL Generation, Review, and Self-Correction

```mermaid
flowchart LR
    S(["Start"]) --> LT["List Allowlisted Tables<br/>(from ontology)"]
    LT --> RS["Select Relevant Tables"]
    RS --> RSc["Inspect Live Schema<br/>DDL + sample rows"]
    RSc --> GQ["Generate SQL or Answer<br/>Ontology + Schema -> reasoning + SQL or final answer"]
    GQ --> DEC{"SQL query<br/>& loops < 5?"}
    DEC -->|"no"| E(["End: Final Answer"])
    DEC -->|"yes"| CQ["Review SQL<br/>Second LLM bug & join check"]
    CQ --> RQ["Execute Read-Only SQL<br/>Strict DDL/DML guard"]
    RQ -->|"rows or SQL error"| GQ
```

Every SQL generation step outputs a validated payload requiring explicit reasoning plus **exclusively** either a SQL query or a final answer (never both, never neither). Before any query touches PostgreSQL, a dedicated **SQL review** step checks it for classic SQL bugs—`NOT IN` with `NULL`, `UNION` vs. `UNION ALL`, exclusive `BETWEEN` bounds, type mismatches, quoting, and join columns. If execution returns an error or unexpected empty result, the output loops back into query generation for self-correction, capped at a fixed loop budget (e.g., 5 iterations).

### Playbook 3: Agentic Document RAG with Defence-in-Depth Verification

```mermaid
flowchart TD
    S(["Start"]) --> GR["Scope Guardrail<br/>Score 0-100 (threshold 60)<br/>Fails CLOSED on error"]
    GR -->|"< 60"| OOS["Polite Out-of-Scope Refusal"]
    GR -->|">= 60"| R["Plan Retrieval<br/>(bounded: max 2 attempts)"]
    R -->|"exhausted"| AB0["Abstain: Max Attempts"]
    R -->|"retrieve"| TR["Hybrid Retrieval + Rerank<br/>BM25 + kNN + RRF, floor 0.25"]
    TR --> CR["Layer 1: Retrieval Confidence<br/>0.7*top1 + 0.3*mean(top3) >= 0.35"]
    CR -->|"low confidence / 0 docs"| AB1["Abstain: Low Retrieval Confidence"]
    CR -->|"pass"| GD["Grade Relevance<br/>Binary judge (fails OPEN)"]
    GD -->|"irrelevant"| RW["Rewrite Query"]
    RW --> R
    GD -->|"relevant"| GA["Generate Answer<br/>Mandatory [Source: ID] citations"]
    GA --> VA["Validate Answer (shared pipeline)"]
    VA --> L2["Layer 2: Strict Citation Check (always-on)<br/>verify [Source: ID] vs retrieved set<br/>(free-form titles rejected)"]
    L2 -->|"unverified / missing citation"| AB2["Abstain: Citation Mismatch"]
    L2 -->|"valid (or clean refusal)"| L3["Layer 3: Grounding Judge (always-on)<br/>supported / partial / unsupported<br/>threshold >= 0.6 (fails CLOSED)"]
    L3 -->|"unsupported or < 0.6"| AB3["Abstain: Ungrounded Answer"]
    L3 -->|"supported / partial"| E(["End: Verified Answer"])
```

Post-generation verification (Layers 2 and 3) is **always-on** and lives in a shared answer-validation pipeline reused across both document and graph agents:

- **Strict canonical-ID citations**: Every non-refusal answer must cite retrieved evidence using a strict canonical document-ID format such as `[Source: <document ID>]` (for example, `[Source: 1706.03762]` in a research corpus, normalizing version suffixes and catching multiline citation tags). Free-form titles inside citation tags and IDs absent from the retrieved set are rejected immediately—eliminating fuzzy title-matching loopholes. If the model explicitly declines with an insufficient-information response, citation checks are bypassed so valid refusals are not penalized.
- **Asymmetric fail-safe judgement**: The LLM judgement gates fail in opposite directions based on the asymmetric cost of error:
    - **Guardrail** and **Abstention Judge** **fail closed**: if the guardrail model fails, it defaults below the acceptance threshold (e.g., `50` vs. `60`) and refuses; if the abstention judge fails, it defaults to `partial` below the confidence threshold (e.g., `0.5` vs. `0.6`) and abstains. Passing `partial` answers append an explicit incompleteness note.
    - **Document Grading** **fails open**: if the grader model fails, it falls back to a minimal context-length heuristic (`> 50` characters) and proceeds to generation (which is still protected downstream by citation validation and the abstention judge), avoiding unnecessary refusals when good context was already retrieved.

### Playbook 4: Agentic Graph Search

Rather than treating the Dual-Level Knowledge Graph as an unguarded retrieval script, a dedicated **Graph Search agent** (usable standalone or as a Knowledge Router companion) runs the same defence-in-depth state machine over graph-structured context:

```mermaid
flowchart LR
    S(["Start"]) --> GR["Scope Guardrail<br/>(fails CLOSED)"]
    GR -->|">= 60"| R["Plan Retrieval<br/>(max 2 attempts)"]
    R --> TR["Graph Retrieval<br/>Dual-Level KG + PathRAG<br/>chunk floor 0.25"]
    TR --> CR["Retrieval Confidence<br/>threshold >= 0.35"]
    CR -->|"pass"| GD["Grade Relevance<br/>(fails OPEN)"]
    GD -->|"irrelevant"| RW["Rewrite Query"]
    RW --> R
    GD -->|"relevant"| GA["Generate Answer<br/>Structured KG sections +<br/>[Source: ID] citations"]
    GA --> VA["Validate Answer<br/>Shared Verification Pipeline<br/>(Citations + Grounding Judge)"]
    VA --> E(["End: Verified Answer +<br/>Entities, Relations & Paths"])
```

- **Structured Graph Synthesis**: Generation formats supported evidence into explicit markdown sections—**Direct Answer**, **Key Entities & Roles**, **Relationships & Multi-Hop Connections**, and **Cross-Document Bridges & Themes**—omitting unsupported sections so the response stays concise and complements (rather than duplicates) narrative prose from hybrid document retrieval.
- **Uniform Grounding Guarantee**: Because post-generation verification runs the exact same shared validation pipeline, entity and path claims are still anchored to retrieved provenance chunks via `[Source: <document ID>]` citations and checked by the fail-closed abstention judge.
- **Inspectable Graph Output**: Alongside the answer and execution trace, the graph agent exposes the retrieval mode (standard KG vs. PathRAG), extracted high-level and low-level keywords, and structured entities, relations, and paths.

---

## How It Works in Practice

Let's trace three concrete questions through the live playbooks.

### Walkthrough A: A Multi-Table Structured Analytics Question

**User question:** *"Which city has the most customers? Return the city name and customer count."*

1. **Routing**: The Knowledge Router detects aggregation and ranking signals (`most`, `count`) and routes solely to the structured database agent.
2. **Introspection**: Table discovery returns the allowlisted tables; the agent selects `customer`, `address`, and `city` based on the ontology edges `customer_has_address` and `address_located_in_city`, and live schema inspection pulls exact column definitions and sample rows.
3. **Ontology-Guided SQL Generation**: Using the canonical join patterns from the ontology, SQL generation emits:
   ```sql
   SELECT ci.city, COUNT(*) AS customer_count
   FROM customer cu
   JOIN address a ON cu.address_id = a.address_id
   JOIN city ci ON a.city_id = ci.city_id
   GROUP BY ci.city_id, ci.city
   ORDER BY customer_count DESC, ci.city ASC
   LIMIT 1
   ```
4. **Review & Execution**: The SQL review step verifies join columns, grouping keys, and deterministic tie-breaking; guarded execution confirms the statement is read-only and runs it against PostgreSQL.
5. **Final Answer**: The agent sees the verified row, emits the final answer (no further SQL needed), and returns the exact city and count—with the executed SQL preserved in response metadata for auditability.

### Walkthrough B: A Research Question with Confidence Verification

**User question:** *"How does multi-head attention work in the Transformer architecture?"*

1. **Scope Guardrail**: Scores the query well above `60` as an in-domain AI research question.
2. **Hybrid Retrieval + Rerank**: Document retrieval runs boosted BM25 and dense kNN search in parallel, fuses results with RRF (`k=60`), reranks the top `2 × K` raw chunks with the cross-encoder, drops chunks scoring below `0.25`, and computes retrieval confidence (`0.7 * top1 + 0.3 * mean(top3)`).
3. **Confidence Gate & Grading**: Retrieval confidence clears `0.35`, and relevance grading confirms the chunks can answer the question—no rewrite loop needed.
4. **Generation & Verification**: Answer generation synthesizes the explanation with explicit `[Source: 1706.03762]` document-ID citations. Post-generation verification runs the shared validation pipeline to confirm every cited ID exists in the retrieved set (Layer 2) and runs the decisions-first abstention judge (Layer 3), returning structured confidence signals, source metadata, and a compact execution trace:
   ```json
   {
     "status": "answered",
     "retrieval_confidence": 0.89,
     "answer_confidence": 0.94,
     "citation_valid": true,
     "abstained": false,
     "trajectory": [
       "scope_guardrail",
       "hybrid_retrieval_and_rerank",
       "check_retrieval_confidence",
       "grade_relevance",
       "generate_answer",
       "validate_citations_and_grounding"
     ]
   }
   ```
   Had the question been about an unindexed document, Layer 1 (low retrieval confidence) would have stopped execution *before* paying for generation—returning an honest, typed abstention instead of a plausible guess.

### Walkthrough C: A Hybrid Question Spanning Both Sources

**User question:** *"How many active rentals are currently out, and what do papers say about reducing hallucination in RAG?"*

1. **Decomposition**: The router identifies both structured database and unstructured document channels, dispatching targeted sub-questions concurrently—and when the knowledge graph is enabled, automatically launching the Graph Search companion agent in parallel with document retrieval.
2. **Parallel Execution**: The SQL agent runs `SELECT COUNT(*) FROM rental WHERE return_date IS NULL` (guided by the rental-domain ontology rules), the document agent runs hybrid retrieval, grading, and citation validation in parallel, and (when enabled) the graph agent extracts entity, relationship, and cross-document bridge insights backed by the same shared verification pipeline.
3. **Synthesis**: Once all branches converge, companion filtering drops the graph branch if it abstained or failed, and final synthesis merges the verified SQL count, primary literature prose, and any unique graph-only connections into one coherent answer without repeating boilerplate.

---

## What Matters Here

Four properties distinguish this behavior from classic RAG:

1. **Completeness on structured questions**: Aggregations and listings execute over the entire database table—never a top-5 chunk sample.
2. **Verifiability by construction**: Structured answers expose the exact SQL that ran; document answers enforce programmatic citation checks against retrieved sources and surface explicit confidence signals (response status, retrieval confidence, citation validity, and abstention flags).
3. **Honest abstention over hallucination laundering**: Three independent gates (retrieval confidence, citation validation, and abstention judge) catch weak recall or ungrounded synthesis before it reaches the user.
4. **Deterministic fixability**: When the assistant gets a business metric wrong, you do not endlessly tweak vague prompt prose—you update a `metric` or `edge` in the YAML ontology. When a document chunk is unfindable, you tune field boosts or enable contextual retrieval. Fixes live in data and contracts.

---

## Architecture in Practice

### Relational SQL and Table Graphs vs. Dedicated Graph Databases

A common architectural crossroads in Semantic RAG is choosing the data engine for structured relationships and knowledge graphs:

- **Dedicated Graph Database (Neo4j / Memgraph + Cypher)**
- **PostgreSQL (Relational SQL + Table Graph) + OpenSearch (Hybrid & Entity/Relation kNN)**

Dedicated graph databases shine when your primary workload is arbitrary-depth graph traversal across a rapidly mutating, deeply linked operational graph. Cypher queries read cleanly for relationship patterns and handle schema evolution gracefully.

However, a strong pragmatic alternative is to use **PostgreSQL + OpenSearch** for *both* structured analytics and the optional knowledge graph—avoiding a separate Neo4j or Memgraph cluster entirely. Here is why that trade-off works well in practice:

```mermaid
flowchart TB
    subgraph pg["PostgreSQL (Single Relational Engine)"]
        REL["Operational Tables + Document Metadata<br/>Exact SQL: JOIN, GROUP BY, CTE Metrics"]
        TG["Table Graph (Optional KG)<br/>Entity Nodes, Relation Edges, Provenance"]
    end

    subgraph os["OpenSearch (Single Search Engine)"]
        HC["Hybrid Chunk Index<br/>BM25 + Dense HNSW kNN + RRF"]
        KV["KG Vector Indices (Optional)<br/>Entity & Relation kNN"]
    end

    subgraph py["Application Layer (In-Memory)"]
        ONT["Versioned YAML Schema Ontology<br/>nodes, edges, metrics, attributes"]
        PATH["PathRAG Subgraph Discoverer<br/>Bounded <= 3-hop DFS + Edge-Flow Ranking"]
    end

    ONT -->|"guides SQL & allowlist"| REL
    KV -->|"seed entities & edge pairs"| TG
    TG -->|"bounded incident edges"| PATH
    PATH -->|"chunk provenance keys"| HC
```

| Dimension | Dedicated Graph DB (Neo4j / Memgraph) | PostgreSQL + YAML Ontology + Table Graph |
|---|---|---|
| **Operational footprint** | Extra stateful cluster, backup pipeline, and query language to operate | Reuses the exact PostgreSQL + OpenSearch stack already running |
| **Aggregations & analytics** | Possible in Cypher, less familiar for financial/tabular CTEs | Native SQL (`WITH`, window functions, exact `DECIMAL` math, date arithmetic) |
| **Schema semantics for LLMs** | Schema flexibility, lower join syntax errors | YAML ontology supplies canonical `JOIN` templates + pre-built SQL `metrics`; live introspection catches migrations |
| **Multi-hop KG traversal** | Native graph engine traversal | Bounded incident-edge query (capped at 500 edges / 100 nodes) + fast in-memory DFS (up to 3 hops) |
| **Provenance & partitioning** | Custom modeling required | Native corpus/partition scoping and `{document_id}:{chunk_index}` keys linking directly into OpenSearch chunks |

The takeaway is pragmatic: **you do not need a dedicated graph database to get graph-guided retrieval or ontology-grounded reasoning.** For 1–3 hop entity paths over bounded seed subgraphs, a relational table graph paired with vector indices and in-memory DFS delivers the retrieval benefit without doubling your database operations burden.

### Memory, Latency, and Performance Considerations

Semantic RAG introduces extra steps—routing, embedding, reranking, SQL review, and verification—so latency and resilience must be engineered deliberately:

- **Two-tier Exact + Semantic Caching (Redis Stack)**:
  Cache misses on full RAG take 15–20 seconds; hits return in **50–100 ms**. Because naive semantic caching risks serving confidently wrong answers to near-miss questions (e.g., *"How does BERT differ from GPT?"* vs. *"How does GPT differ from BERT?"*), we enforce three safeguards:
    1. **Exact SHA-256 layer** partitioned by query, model, result limit, retrieval mode, and category filters.
    2. **Semantic kNN layer** prefiltered by the same parameter hash, requiring a `0.70` cosine floor before computing a blended score (`0.10 * exact + 0.20 * fuzzy + 0.70 * semantic`) that must clear a strict **`0.90` confidence threshold**.
    3. **Zero double-embedding penalty**: on a cache miss, the query embedding computed for the cache lookup is passed straight into hybrid retrieval so the miss path does not pay the ~2-second embedding network round-trip twice.
- **Bounded Execution Everywhere**:
    - Document query rewriting is structurally capped at `2` attempts.
    - SQL self-correction is capped at `5` loops.
    - PathRAG subgraphs are bounded to `500` edges and `100` nodes around retrieved entity seeds—never scanning the full corpus graph.
    - KG context assembly enforces explicit per-block token budgets (`4,000` entities, `4,000` relations, `4,000` paths, `12,000` total).
- **Selective Fault Tolerance & Model Failover**:
    - Transient network/provider errors retry up to 3 times with exponential backoff (starting at 0.5s, capped at 128s) and jitter; validation errors fail fast without wasting backoff time.
    - Every node uses **dual timeouts**: a wall-clock timeout (120s LLM / 60s tool) *and* a stream-idle timeout (30s / 15s) to catch stalled token streams.
    - Terminal failure nodes explicitly opt out of retries and error handlers to prevent infinite error loops.
    - Centralized LLM fallback chains automatically fail over to secondary models on provider errors without duplicating retry code across agent nodes, while failing fast on dead hosts.
- **Disk-Backed Embedding Cache**:
  Caching passage and query vectors locally on disk (namespaced by embedding model) eliminates redundant embedding network round-trips across repeated queries and offline experiment runs.
- **Decisions-First Judgement Calls**:
  High-frequency classification gates (routing, guardrail, document grading, abstention judging) use lightweight binary or categorical decision calls first, falling back to structured chat output only when needed—cutting output tokens and latency.

### Limitations and Trade-offs

An honest architecture names what it costs and what is not yet finished:

1. **Index-time LLM cost**: Both **contextual retrieval** and **dual-level KG extraction** require one LLM call per chunk at index time (plus entity/relation embeddings for KG). Both are intentionally **off by default** behind feature flags so you enable them only when evaluation proves the recall gain justifies the spend.
2. **Graph Search scope & companion overhead**: Running a full Graph Search agent as an automatic parallel companion to document retrieval adds parallel KG retrieval and verification work on document queries. Isolating companion abstentions or failures before synthesis keeps the primary document path safe, while keeping standalone hybrid-chunk retrieval available for lower-latency use cases.
3. **Ontology maintenance**: The YAML schema ontology acts like an API contract. While live DDL introspection protects against minor column additions, major schema or business-rule changes still require updating `edges` and `metrics` in version control.
4. **Vector garbage collection on KG re-indexing**: Replacing graph data for a single document cleanly strips orphaned rows in PostgreSQL, but global cleanup of stale entity/relation vectors in OpenSearch requires a broader compaction pass.
5. **TTL-based cache freshness**: Cached responses expire on a 6-hour TTL rather than invalidating automatically upon re-indexing—acceptable for daily-ingested corpora, but real-time domains require corpus-version keys.

---

## Overall System Workflow

Putting ingestion, storage, caching, routing, specialized agents, and observability together gives the complete end-to-end architecture:

```mermaid
flowchart TB
    subgraph ingest["Offline Ingestion & Indexing (Write Path)"]
        PDF["Documents / PDFs"] --> PARSE["Structure-Aware Parser<br/>Markdown + Section Breadcrumbs"]
        PARSE --> PG_P[("PostgreSQL<br/>Metadata + Sections")]
        PG_P --> CHUNK["Hierarchical Chunker<br/>+ Optional LLM Contextualization"]
        CHUNK --> OS_C[("OpenSearch<br/>Hybrid Chunk Index<br/>BM25 + Dense HNSW")]
        OS_C -.->|"optional KG job"| KG_EX["LLM Entity/Relation Extract"]
        KG_EX -.-> PG_KG[("PostgreSQL<br/>Table Graph (Nodes & Edges)")]
        KG_EX -.-> OS_KG[("OpenSearch<br/>Entity & Relation Vectors")]
    end

    subgraph serve["Online Serving (Read Path)"]
        U["User Question"] --> CACHE{"Redis Two-Tier Cache<br/>Exact SHA-256 + Semantic >= 0.90"}
        CACHE -->|"hit (50-100ms)"| RESP["API Response<br/>Answer + Citations/SQL + Trajectory"]
        CACHE -->|"miss"| ROUTER["Knowledge Router<br/>Classify & Parallel Fan-Out"]

        ROUTER -->|"database"| SQLA["Text-to-SQL Agent<br/>YAML Ontology + Live Schema<br/>Generate -> Review -> Guarded SQL"]
        ROUTER -->|"documents"| DOCA["Agentic Document RAG<br/>Guardrail -> Hybrid RRF + Rerank<br/>Confidence -> Grade -> Rewrite<br/>Shared Verification Pipeline"]
        ROUTER -.->|"parallel companion (if KG enabled)"| KGA["Graph Search Agent<br/>Guardrail -> Dual-Level KG + PathRAG<br/>Confidence -> Grade -> Rewrite<br/>Shared Verification Pipeline"]
        SQLA --> PG_OP[("PostgreSQL<br/>Operational Tables")]
        DOCA --> OS_C
        KGA -.-> PG_KG
        KGA -.-> OS_KG
        KGA -.-> OS_C

        SQLA --> SYN["Filter & Synthesize"]
        DOCA --> SYN
        KGA -.-> SYN
        SYN --> CACHE
        SYN --> RESP
    end

    subgraph obs["Observability & Evaluation"]
        RESP -.->|"traces + spans"| TRACE["Observability & Tracing<br/>(e.g., Langfuse)"]
        RESP -.->|"per-request steps/events"| TRAJ["Execution Trajectory"]
        TRACE --> EV["Three Evaluation Loops<br/>Live LLM Judges · Offline Retrieval · SQL Execution Accuracy"]
        EV -.->|"scores + human feedback"| TRACE
    end
```

Notice the clean separation of concerns: the **write path** (parsing, chunking, optional contextualization, optional KG extraction) is completely decoupled from the **read path** (caching, routing, guarded SQL, verified document RAG), so heavy ingestion never adds latency to user requests.

---

## How to Check Assistant Answer Quality

A Semantic RAG system cannot rely on eyeballing five examples after a prompt tweak. Because failure modes differ across layers—retrieval miss, ungrounded generation, bad SQL join, or silent live-traffic drift—we run **three complementary evaluation loops** on top of one shared evaluation core (normalized sample schema, pluggable metrics, and versioned JSON reports):

```mermaid
flowchart LR
    subgraph loop1["1. Production Trace Loop"]
        LT["Unscored Live Traces<br/>(last 24h)"] --> LJ["LLM Judges:<br/>relevancy, helpfulness,<br/>conciseness, hallucination, toxicity"]
        HF["Human User Feedback"] --> TS["Trace Scores & Drift Tracking"]
        LJ --> TS
    end

    subgraph loop2["2. Offline Retrieval Experiment Loop"]
        CORP["Isolated Test Partition<br/>Auto-generated Q/A"] --> RET["In-Process Retrieval<br/>(Hybrid RRF / KG / PathRAG)"]
        RET --> RM["Retrieval Judges:<br/>relevance, utilization,<br/>precision, recall"]
    end

    subgraph loop3["3. Text-to-SQL Execution Loop"]
        GOLD["Golden Questions +<br/>Reference SQL"] --> SQA["Text-to-SQL Agent<br/>(Ontology + Review Loop)"]
        SQA --> EXEC["Read-Only Execution<br/>Compare Normalized Result Sets"]
        EXEC --> ACC["Execution Accuracy (0.0 / 1.0)"]
    end
```

1. **Per-request execution trajectories (structural verification)**: Every agentic response records a lightweight execution trajectory (steps, tool events, and summary). Beyond semantic judging, automated tests assert behavior cheaply: *"Did retrieval run before generation?"*, *"Did the rewrite loop stay at or under 2 attempts?"*, *"Did an off-corpus query trigger a retrieval-layer abstention?"*
2. **Production trace scoring + human feedback**: A batch evaluator pulls unscored traces from the last 24 hours, scores each against prompt-defined metrics (relevancy, helpfulness, conciseness, hallucination, toxicity), and writes numeric scores back onto the original traces—right alongside human feedback so you can eventually measure whether your automated judges actually agree with your users.
3. **Offline retrieval experiments**: An isolated index partition runs identical question sets across retrieval configurations (hybrid RRF, KG, PathRAG, contextualization toggles, boost weights) and decomposes quality into context relevance, context utilization, context precision, and context recall. Separating retrieval metrics from generation metrics prevents blaming the LLM for a chunking bug—or blaming the index for a generator refusal.
4. **Text-to-SQL execution accuracy**: Instead of judging SQL text cosmetically, the SQL evaluator runs the agent against golden question/reference-SQL pairs, executes both the generated query and the reference query read-only against PostgreSQL, normalizes both result sets, and scores exact execution match (`1.0` or `0.0`). Whenever you add an ontology edge or refine a business metric, execution accuracy tells you immediately whether join correctness improved.

---

## Value of the Approach

Moving from naive vector-similarity RAG to Semantic RAG changes what an AI assistant can reliably own in production:

- **Right tool for the right question**: Aggregates, filters, and business formulas run as verified SQL against relational data; conceptual questions run through boosted hybrid retrieval and cross-encoder reranking; thematic multi-hop questions can leverage graph-guided entity/relation paths.
- **Trustworthy by default**: Explicit confidence thresholds, programmatic citation validation, SQL review nodes, and fail-closed abstention judges replace confident hallucinations with either verifiable answers or honest refusals.
- **Maintainable engineering surface**: Business logic lives in a version-controlled YAML ontology, retrieval behavior lives in measurable configuration knobs, and every request leaves a full trace and trajectory.
- **Pragmatic infrastructure**: Reusing PostgreSQL and OpenSearch for operational tables, hybrid chunks, and table-graph provenance keeps the operational footprint lean while leaving room to scale.

---

## Conclusion

Classic RAG proved that pairing an LLM with search is useful. Production deployments proved that **text similarity alone is not understanding**.

An LLM cannot reliably count rows from five text fragments, infer company-specific financial formulas from raw column names, or decide on its own when retrieved context is too weak to trust. Those responsibilities belong to explicit engineering layers outside the model:

- a **curated schema ontology** that gives structured data meaning,
- a **multi-source router** that sends each question to the engine built to answer it,
- **hybrid retrieval, reranking, and optional graph routing** that preserve both exact identifiers and conceptual relationships,
- **defence-in-depth verification** that checks SQL before execution and checks citations and grounding before responding, and
- **multi-loop evaluation** that measures retrieval recall, SQL execution accuracy, and live traffic drift continuously.

When you stop asking a language model to guess the structure of your world and instead give it a formal model to reason over, the assistant stops merely generating plausible prose—and starts delivering answers you can verify, debug, and trust.

---

## Explore the Reference Implementation

If you want to inspect how these patterns translate into production code—or run the full stack locally with Docker—explore the reference implementation in this repository:

- **[Project Overview & Quick Start](../README.md)** — launch the API, PostgreSQL, OpenSearch, Redis, and tracing services locally.
- **[Architecture Deep Dive](ARTICLE.md)** — an implementation-level walkthrough of ingestion, hybrid retrieval, agent orchestration, fault tolerance, semantic caching, and production trade-offs.
- **[Onboarding & Project Layout](onboarding.md)** — directory structure, service endpoints, and how agents, domain modules, and API adapters are wired together.
- **[Hybrid Search & OpenSearch Design](opensearch-search.md)** — index mappings, BM25 field boosts, kNN settings, and RRF fusion details.
- **[Dual-Level Knowledge Graph & PathRAG](knowledge-graph.md)** — extraction pipeline, relational table-graph schema, vector indices, and bounded multi-hop path discovery.
- **[Evaluation Framework](evals.md)** — live trace scoring, offline retrieval experiments, and Text-to-SQL execution-accuracy benchmarks.
