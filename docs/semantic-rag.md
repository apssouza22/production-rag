# Stop Asking LLMs to Guess Your Schema. Give Your LLM a World Model

## Contents

- [Where Classic RAG Fails](#where-classic-rag-fails)
- [Limitation of Language Models: No World Model](#limitation-of-language-models-no-world-model)
- [Our Hypothesis](#our-hypothesis)
- [Our Approach: Semantic RAG](#our-approach-semantic-rag)
- [Domain Example: Operational Relational Analytics](#domain-example-operational-relational-analytics)
- [What We Use to Build the Knowledge Base](#what-we-use-to-build-the-knowledge-base)
    - [Data](#data)
    - [Data Model: Minimal Modeling and the Schema Ontology](#data-model-minimal-modeling-and-the-schema-ontology)
- [Tools: How the Assistant Inspects and Queries Data](#tools-how-the-assistant-inspects-and-queries-data)
- [Playbook: Text-to-SQL Generation, Review, and Self-Correction](#playbook-text-to-sql-generation-review-and-self-correction)
- [How It Works in Practice](#how-it-works-in-practice)
    - [Walkthrough A: A Multi-Table Relational Aggregation](#walkthrough-a-a-multi-table-relational-aggregation)
    - [Walkthrough B: A Derived Business Formula via a Canonical Metric](#walkthrough-b-a-derived-business-formula-via-a-canonical-metric)
    - [Walkthrough C: Catching Subtle SQL Traps with Review and Self-Correction](#walkthrough-c-catching-subtle-sql-traps-with-review-and-self-correction)
- [What Matters Here](#what-matters-here)
- [Architecture in Practice](#architecture-in-practice)
    - [Relational SQL + Schema Ontology vs. Dedicated Graph Databases](#relational-sql--schema-ontology-vs-dedicated-graph-databases)
- [Value of the Approach](#value-of-the-approach)
- [Conclusion](#conclusion)
- [Explore the Reference Implementation](#explore-the-reference-implementation)

---

One of the most common tasks for an AI agent is answering questions over an organization's operational data—orders, customers, inventories, financial ledgers, and product catalogs.

Today, that capability is almost always approached with Retrieval-Augmented Generation (RAG). The recipe looks deceptively simple: serialize records or documents into chunks, embed them into a vector store, fetch the top-N passages for a user query, and ask a language model to write an answer.

It demos beautifully. Then real users show up and ask analytical, relational, or business-rule questions that expose how fragile a vector-only pipeline actually is.

In this article, we walk through where classic RAG breaks down on structured domains, why the root cause is the lack of an explicit domain model, and how to design a **Semantic RAG** architecture centered on a **Minimal Modeling data model**, a version-controlled **Schema Ontology**, live schema introspection, and **guarded, review-driven SQL execution**.

> **Want to see this running in code?** This article focuses on the architectural approach and design trade-offs rather than code walkthroughs. Every pattern described here is backed by a working reference implementation in this repository—see [Explore the Reference Implementation](#explore-the-reference-implementation) at the end to run the stack locally or browse the source.

---

## Where Classic RAG Fails

Across production AI deployments—whether in commerce, analytics, finance, or operations—the classic pipeline hits the same wall:

`vector search -> take top-N chunks -> stuff into LLM prompt -> generate`

This pipeline treats every question as a text-similarity problem and ignores the underlying structure of the data. Three classes of queries fail reliably.

### 1. Queries like "How many?" and "Show all"

Consider straightforward operational questions:

- *"How many films are in the Comedy category?"*
- *"How many rentals have not been returned yet?"*
- *"Which store generated the highest total payment revenue?"*

In a relational database, these are exact aggregations over foreign keys and predicates (`COUNT(*)`, `SUM(amount)`, `return_date IS NULL`). A classic RAG assistant instead retrieves top-5 or top-10 text fragments, sees only a tiny sample of records, and either guesses a count or returns an incomplete list. The user asked for an exact aggregate; vector search can only ever offer a sample.

### 2. When you need a precise business formula, not a guess

Some questions have zero tolerance for "close enough":

- *"What is customer 148's outstanding balance?"* — this is not a stored column; it is a domain rule combining rental rates, per-day late fees on overdue returns, and all payments made up to the effective date.
- *"Which customers qualify for the quarterly rewards program?"* — eligibility depends on exact payment-count thresholds, minimum spend, and rolling calendar windows.

Pure semantic similarity—or even naive Text-to-SQL over raw table definitions—produces answers that *read* confidently even when the numbers are approximated or the formula drifts from company rules.

### 3. Relational and multi-hop domain questions

Consider questions whose answers live in *relationships* across normalized tables rather than inside a single row or paragraph:

- *"Which actor appears in the most films, and how many?"* (requires traversing `actor -> film_actor -> film` with grouping and deterministic tie-breaking).
- *"Which city has the most customers?"* (requires traversing `customer -> address -> city` and aggregating across foreign keys).
- *"How much total revenue did each film category generate?"* (requires a five-table join chain from `payment` through `rental`, `inventory`, `film`, and `film_category` to `category`).

Naive RAG matches surface vocabulary. It does not understand join paths, foreign-key semantics, or multi-hop relational logic.

---

## Limitation of Language Models: No World Model

All three failure modes trace back to one reality: language models do not possess an explicit, queryable world model of your domain.

To an LLM, table relationships, join keys, and business formulas are statistical patterns compressed into weights. Even if you paste raw `CREATE TABLE` DDL into a prompt, DDL tells the model *how data is stored*, not *what it means*. Without an explicit semantic layer, the model predicts plausible continuations rather than executing formal domain logic. In practice, that surfaces as:

- **Invented joins or columns** when translating questions into database queries.
- **Inconsistent business formulas**—improvising how derived metrics like "customer balance" are calculated on every request, such as including late fees on one run and omitting them on the next.
- **Silent SQL bugs**—`NOT IN` traps with nullable columns, wrong grouping keys, or ambiguous joins that execute without error and return subtly wrong numbers.
- **Unbounded schema exposure**—querying internal audit tables, staging views, or uncurated columns that were never meant for user-facing analytics.

For systems where numerical accuracy and auditability matter, asking the LLM to *be* the database and domain ontologist is the wrong division of labor.

---

## Our Hypothesis

We start from a simple architectural principle: **the domain model should be authored explicitly and stored outside the LLM.**

The LLM stops acting as a fuzzy memory bank and becomes a **semantic translator and query planner**—understanding user intent, consulting a curated domain ontology, inspecting live database schemas, translating questions into formal SQL, and verifying the query before execution.

Concretely, instead of relying on vector search over flattened text—or dumping raw DDL into a single prompt—we:

1. **Externalize domain structure into a Schema Ontology**—explicitly defining curated tables (nodes), columns (attributes), directed relationships (edges), and canonical business formulas (metrics) in version control.
2. **Pair semantic contracts with live introspection and guarded SQL**—combining ontology meaning with live DDL, sample rows, table allowlisting, and strict read-only execution.
3. **Encode SQL reasoning as a bounded state machine**—requiring structured reasoning, a dedicated second-pass SQL review step, and bounded self-correction loops when queries fail or need refinement.

---

## Our Approach: Semantic RAG

```mermaid
flowchart LR
    subgraph classic["Classic RAG"]
        CQ["User Query"] --> CV["Vector Search<br/>top-N chunks"]
        CV --> CL["LLM Prompt"]
        CL --> CA["Approximated Answer"]
    end

    subgraph semantic["Ontology-Guided SQL Semantic RAG"]
        SQ["User Query"] --> ONT["Schema Ontology<br/>Nodes · Edges · Metrics · Attributes"]
        ONT --> INSP["Live Schema Inspection<br/>Allowlisted DDL + Sample Rows"]
        INSP --> GEN["SQL Generation<br/>Structured Reasoning + Query"]
        GEN --> REV["SQL Review Gate<br/>Join, Null & Formula Checks"]
        REV --> EXEC["Guarded Read-Only SQL<br/>PostgreSQL Execution"]
        EXEC -->|"rows or error<br/>(bounded loop)"| GEN
        EXEC --> SA["Exact, Auditable Answer<br/>+ Executed SQL"]
    end
```

When a question arrives, the system does not blindly embed it and grab five text chunks. Instead:

1. **Semantic grounding comes first**: The agent starts with a version-controlled **Schema Ontology** that defines approved tables, canonical `JOIN` templates, and exact SQL business metrics—eliminating guesswork about domain rules.
2. **Live introspection supplies physical truth**: After selecting the relevant tables from the allowlist, the agent inspects live DDL column types and a handful of current sample rows so its SQL matches the actual database state.
3. **Generation is separated from review and execution**: The model emits structured reasoning alongside a candidate SQL query, a dedicated review step audits that SQL for classic relational bugs, and a read-only guard executes it safely against PostgreSQL—looping back for bounded self-correction if an error occurs.
4. **Every answer is auditable by construction**: Outputs are backed by exact database result sets and the exact SQL statements executed to produce them.

*(In broader enterprise platforms, this ontology-guided SQL engine also composes cleanly behind a multi-source router alongside unstructured document search—each answering the class of questions its storage engine was built for.)*

---

## Domain Example: Operational Relational Analytics

To make the data model and SQL approach concrete, consider a normalized operational database—such as the classic 15-table **DVD Rental Analytics** schema (Pagila)—tracking films, actors, categories, languages, physical store inventories, retail stores, staff, customers, addresses, cities, countries, rental checkouts/returns, and partitioned payments.

Real questions over this schema immediately span all three failure modes of classic RAG:

- **Exact aggregations & filtering**
  - *"How many films have never been rented?"*
  - *"How many rentals have not been returned yet?"*
- **Multi-table relational traversals**
  - *"Which city has the most customers?"* (`customer -> address -> city`)
  - *"Which film category generated the highest total sales?"* (`payment -> rental -> inventory -> film -> film_category -> category`)
- **Derived business formulas**
  - *"Which customer has the highest outstanding balance?"* (rental fees + overdue per-day late charges − payments up to the effective date)
  - *"Which physical copies of a film are currently in stock at store 1?"* (inventory rows with no active unreturned rental)

---

## What We Use to Build the Knowledge Base

### Data

Rather than flattening operational tables into text blobs, the architecture separates **physical storage**, **semantic meaning**, and **live physical metadata**:

| Layer | Storage | What It Holds | Role |
|---|---|---|---|
| **Relational business data** | PostgreSQL | Normalized operational tables (e.g., `film`, `actor`, `inventory`, `rental`, `payment`, `customer`, `store`) | Exact filters, joins, counts, revenue, and balance calculations |
| **Schema ontology** | Versioned YAML | Curated `nodes`, `edges`, `metrics`, and `attributes` | Authoritative semantic contract, join templates, canonical metrics, and table allowlist |
| **Live schema catalog** | PostgreSQL system metadata | On-demand `CREATE TABLE` DDL and a few current sample rows per selected table | Physical ground truth for column names, types, and value formatting without stale snapshots |

### Data Model: Minimal Modeling and the Schema Ontology

Raw DDL tells an LLM *how data is stored*, not *how the business thinks about it*. To teach the assistant *how the domain works*, we separate structural meaning from physical storage using a modeling pattern inspired by **Minimal Modeling**—decomposing the relational domain into four first-class primitives:

- **Nodes (Anchors / Tables)** — the curated business entities the assistant is allowed to query. Nodes double as the **table allowlist**, keeping internal, staging, or sensitive tables completely out of reach.
- **Attributes (Columns)** — column-level semantics, units, and value conventions, plus an `embeddable` flag indicating whether vector search is available for the field.
- **Edges (Directed Relationships)** — explicit, named foreign-key paths between tables (including nullable or many-to-many links), paired with working `JOIN` SQL so the model never invents join keys.
- **Metrics (Canonical Business Formulas)** — version-controlled SQL definitions (including multi-CTE calculations) for derived concepts like outstanding balance, active rentals, or store revenue, eliminating formula drift across requests.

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
        bool embeddable "Vector search available"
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
        bool embeddable "Vector search available"
    }

    ONTOLOGY_NODE ||--o{ ONTOLOGY_ATTRIBUTE : "has columns"
    ONTOLOGY_NODE ||--o{ ONTOLOGY_EDGE : "connects via"
    ONTOLOGY_NODE ||--o{ ONTOLOGY_METRIC : "defines analytics"
```

Every object carries lightweight metadata designed specifically for LLM reasoning:

- **`description`** — concise business semantics telling the model *when* and *why* to use a table, edge, or metric.
- **`query` (few-shot SQL pattern)** — a working PostgreSQL query or `JOIN` template that acts as an in-context example, sharply reducing syntax, quoting, and join-key errors.
- **`embeddable` (`true`/`false`)** — indicates whether vector search is available for the field.

Static sample rows are deliberately omitted from ontology nodes: a live schema-inspection tool fetches current DDL and a few sample rows per selected table at query time, avoiding stale snapshots and redundant prompt tokens.

Here is an abbreviated excerpt showing how a rental-domain ontology encodes a table node, a directed relationship edge, a multi-CTE business metric, and column attributes:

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
  - node_id: film
    attribute: rental_rate
    description: Rental rate; Decimal amount.
    embeddable: false
```

Treating the ontology as a **versioned engineering contract** unlocks three operational guarantees at startup:

1. **Fail-fast validation**: The YAML ontology is validated against a strict schema at startup so broken definitions fail before serving traffic.
2. **Single source of truth in prompts**: Nodes, edges, and metrics are formatted into the SQL agent's system instructions as the **sole authoritative source** of joins and business formulas.
3. **Enforced table allowlisting**: The set of node IDs directly drives database tool allowlisting, ensuring the agent can only inspect and query approved tables.

---

## Tools: How the Assistant Inspects and Queries Data

Once the relational database and schema ontology are in place, the assistant interacts with live data through three tightly scoped SQL tools over PostgreSQL:

- **Table discovery** — lists only the allowlisted tables derived from the ontology's nodes, ensuring the model never sees or queries unapproved tables.
- **Live schema inspection** — fetches exact `CREATE TABLE` DDL (column names, types, constraints) and a few live sample rows for the specific tables selected for the question.
- **Guarded read-only SQL execution** — executes SQL through a strict read-only guard that rejects empty queries, blocks all DDL/DML keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `TRUNCATE`, `GRANT`, `REVOKE`), and enforces that every statement begins with `SELECT` or `WITH`.

### Why Pair a Static Ontology with Live Introspection?

Either mechanism alone leaves a blind spot:

- **Live DDL alone lacks business semantics** — column names do not tell an LLM how `customer_balance` combines late fees and payments, or which join path is canonical when multiple foreign keys exist.
- **A static YAML ontology alone drifts from physical reality** — hand-copying column types and sample rows into YAML bloats prompts and goes stale after migrations.

Combining both gives a clean separation of responsibilities: **the ontology supplies meaning** (canonical joins, derived business metrics, approved scope), while **live introspection supplies physical ground truth** (exact column names, types, and current sample values).

---

## Playbook: Text-to-SQL Generation, Review, and Self-Correction

Tools alone are not enough—a single prompt that writes and runs SQL in one shot still suffers from silent join bugs, null traps, and runaway retries. Instead, the SQL reasoning loop is encoded as an explicit, bounded **state machine**:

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

Four design choices make this playbook reliable in production:

1. **Scoped schema discovery before query writing**: The agent lists allowlisted tables, uses ontology edges to pick only the tables relevant to the question, and inspects live DDL + sample rows for just that subset—keeping context focused and token usage low.
2. **Exclusive structured output**: Every generation step outputs a validated payload containing explicit reasoning plus **exclusively** either a candidate SQL query or a final answer (never both, never neither). This enforces a clean transition between querying and answering.
3. **Dedicated second-pass SQL review**: Before any query touches PostgreSQL, a dedicated review step audits it for classic relational pitfalls—`NOT IN` with nullable columns, `UNION` vs. `UNION ALL`, exclusive `BETWEEN` bounds, type mismatches, identifier quoting, grouping keys, and adherence to ontology join paths.
4. **Guarded execution with bounded self-correction**: After passing the read-only guard, the database result (rows or a PostgreSQL error message) feeds back into the generation step. If a query fails or returns an unexpected empty set, the agent inspects the feedback and revises its SQL—capped at a strict loop budget (e.g., 5 iterations) so execution always terminates cleanly.

---

## How It Works in Practice

Let's trace three concrete questions through the ontology and SQL playbook.

### Walkthrough A: A Multi-Table Relational Aggregation

**User question:** *"Which city has the most customers? Return the city name and customer count."*

1. **Table Discovery & Selection**: Table discovery returns the allowlisted tables. Consulting the ontology edges `customer_has_address` and `address_located_in_city`, the agent selects `customer`, `address`, and `city`.
2. **Live Introspection**: Live schema inspection pulls exact column definitions and sample rows for those three tables.
3. **Ontology-Guided SQL Generation**: Following the canonical join patterns from the ontology, SQL generation emits:
   ```sql
   SELECT ci.city, COUNT(*) AS customer_count
   FROM customer cu
   JOIN address a ON cu.address_id = a.address_id
   JOIN city ci ON a.city_id = ci.city_id
   GROUP BY ci.city_id, ci.city
   ORDER BY customer_count DESC, ci.city ASC
   LIMIT 1
   ```
4. **Review & Execution**: The SQL review step verifies join columns, grouping keys (`ci.city_id, ci.city` to avoid colliding same-named cities in different countries), and deterministic tie-breaking; guarded execution confirms the query is read-only and executes it against PostgreSQL.
5. **Final Answer**: The agent reads the exact row returned by PostgreSQL, emits the final answer, and preserves the executed SQL in response metadata for auditability.

### Walkthrough B: A Derived Business Formula via a Canonical Metric

**User question:** *"Which customer has the highest outstanding balance?"*

1. **Why naive approaches fail**: There is no `balance` column in the `customer` table. Without an ontology, an LLM either guesses a simplified `SUM(rental_rate) - SUM(payment.amount)` (silently dropping overdue late fees) or invents a different formula on every run.
2. **Ontology Metric Match**: The agent matches the question to the canonical `customer_balance` metric in the YAML ontology, whose definition explicitly combines rental fees, per-day overdue charges on returned rentals, and total payments up to the effective timestamp.
3. **Metric-Grounded SQL Generation**: After inspecting the live schemas for `customer`, `rental`, `inventory`, `film`, and `payment`, the agent adapts the canonical multi-CTE SQL template to rank customers by balance:
   ```sql
   WITH as_of AS (
     SELECT NOW()::timestamptz AS effective_date
   ),
   rental_fees AS (
     SELECT r.customer_id, COALESCE(SUM(f.rental_rate), 0) AS amount
     FROM rental r
     JOIN inventory i ON i.inventory_id = r.inventory_id
     JOIN film f ON f.film_id = i.film_id
     CROSS JOIN as_of a
     WHERE r.rental_date <= a.effective_date
     GROUP BY r.customer_id
   ),
   late_fees AS (
     SELECT r.customer_id,
       COALESCE(SUM(
         CASE
           WHEN r.return_date IS NOT NULL
             AND (r.return_date - r.rental_date) > (f.rental_duration * INTERVAL '1 day')
           THEN EXTRACT(EPOCH FROM ((r.return_date - r.rental_date) - (f.rental_duration * INTERVAL '1 day'))) / 86400
           ELSE 0
         END
       ), 0) AS amount
     FROM rental r
     JOIN inventory i ON i.inventory_id = r.inventory_id
     JOIN film f ON f.film_id = i.film_id
     CROSS JOIN as_of a
     WHERE r.rental_date <= a.effective_date
     GROUP BY r.customer_id
   ),
   payments AS (
     SELECT p.customer_id, COALESCE(SUM(p.amount), 0) AS amount
     FROM payment p
     CROSS JOIN as_of a
     WHERE p.payment_date <= a.effective_date
     GROUP BY p.customer_id
   )
   SELECT
     c.customer_id,
     c.first_name,
     c.last_name,
     COALESCE(rf.amount, 0) + COALESCE(lf.amount, 0) - COALESCE(pay.amount, 0) AS customer_balance
   FROM customer c
   LEFT JOIN rental_fees rf ON rf.customer_id = c.customer_id
   LEFT JOIN late_fees lf ON lf.customer_id = c.customer_id
   LEFT JOIN payments pay ON pay.customer_id = c.customer_id
   ORDER BY customer_balance DESC, c.customer_id ASC
   LIMIT 1
   ```
4. **Review, Execution & Audit**: The SQL review step checks that `LEFT JOIN` + `COALESCE` preserve customers with zero payments or zero late fees, read-only execution computes the exact numeric result over the full dataset, and the final answer reports the exact customer and balance alongside the executed SQL.

### Walkthrough C: Catching Subtle SQL Traps with Review and Self-Correction

**User question:** *"How many physical copies are currently available in stock at store 1?"*

1. **The hidden SQL trap**: A common LLM mistake for availability questions is writing `WHERE i.inventory_id NOT IN (SELECT r.inventory_id FROM rental r WHERE r.return_date IS NULL)`. If a subquery ever yields a `NULL`, `NOT IN` silently evaluates to zero rows—and a naive model might also filter on `return_date IS NOT NULL` instead of checking for the absence of an open rental.
2. **Ontology + SQL Review Safeguard**: Guided by the ontology's `inventory_in_stock` metric and audited by the second-pass **SQL review** step, the query uses a null-safe anti-join (`NOT EXISTS`):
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
3. **Bounded Recovery on Runtime Errors**: If a generated query ever hits a PostgreSQL error (such as an invalid type cast or ambiguous column reference), the error message flows straight back into the generation step within the 5-iteration loop budget, allowing the model to fix the SQL deterministically before returning a verified answer.

---

## What Matters Here

Four properties distinguish ontology-guided SQL Semantic RAG from classic vector RAG—and from naive raw-DDL Text-to-SQL:

1. **Completeness on structured questions**: Aggregations, rankings, and listings execute over the entire database table—never a top-5 chunk sample.
2. **Verifiability by construction**: Every answer is backed by exact database rows and exposes the exact SQL statement that produced them.
3. **Safety before execution**: Ontology-driven table allowlisting, a dedicated second-pass SQL review gate, a strict read-only guard, and bounded retry loops prevent both destructive queries and silent SQL bugs from reaching users.
4. **Deterministic fixability**: When the assistant gets a join or business metric wrong, you do not endlessly tweak vague prompt prose—you update an `edge` or `metric` in the version-controlled YAML ontology. Fixes live in data and contracts.

---

## Architecture in Practice

### Relational SQL + Schema Ontology vs. Dedicated Graph Databases

A common architectural crossroads when modeling entities and relationships for an AI assistant is choosing the underlying data engine:

- **Dedicated Graph Database (Neo4j / Memgraph + Cypher)**
- **PostgreSQL (Relational SQL) + Versioned YAML Schema Ontology**

Dedicated graph databases shine when your primary workload is arbitrary-depth graph traversal across a rapidly mutating, deeply linked operational graph. Cypher queries read cleanly for variable-length relationship patterns and handle schema evolution gracefully.

However, when your source of truth already lives in a relational database, adding a **Minimal Modeling Schema Ontology** on top of **PostgreSQL** delivers the semantic clarity of a graph model without introducing a second stateful database cluster:

```mermaid
flowchart TB
    subgraph app["Application Layer"]
        ONT["Versioned YAML Schema Ontology<br/>Nodes · Attributes · Edges · Metrics"]
        AGENT["Text-to-SQL State Machine<br/>Select Tables -> Generate -> Review -> Guard"]
    end

    subgraph pg["PostgreSQL (Single Relational Engine)"]
        CAT["Live Schema Catalog<br/>Exact DDL + Sample Rows"]
        REL["Operational Tables<br/>Exact SQL: JOIN, GROUP BY, Multi-CTE Metrics"]
    end

    ONT -->|"canonical joins, metrics & allowlist"| AGENT
    AGENT -->|"inspect allowlisted tables"| CAT
    CAT -->|"column types & sample values"| AGENT
    AGENT -->|"reviewed, read-only SQL"| REL
    REL -->|"exact rows (or SQL error feedback)"| AGENT
```

| Dimension | Dedicated Graph DB (Neo4j / Memgraph) | PostgreSQL + YAML Schema Ontology |
|---|---|---|
| **Operational footprint** | Extra stateful cluster, sync/ETL pipeline, backup strategy, and query language to operate | Queries the operational PostgreSQL database directly—no data duplication or sync lag |
| **Aggregations & financial analytics** | Possible in Cypher, less natural for multi-CTE tabular and financial rules | Native SQL (`WITH`, window functions, exact `DECIMAL` math, date/interval arithmetic) |
| **Schema semantics for LLMs** | Explicit nodes and edges lower join-syntax errors | Minimal Modeling YAML supplies explicit `nodes`, `edges` (`JOIN` templates), `attributes`, and canonical SQL `metrics` |
| **Physical schema evolution** | Flexible property graph | Live DDL introspection automatically reflects column additions and current sample values |
| **Governance & auditability** | Requires custom query guards and rule enforcement | Ontology node list enforces table allowlisting; read-only guard + SQL review gate validate every query |

The takeaway is pragmatic: **you do not need a dedicated graph database to give an LLM a graph-like semantic model of your domain.** By expressing your relational schema as explicit nodes, attributes, directed edges, and canonical SQL metrics in versioned YAML, you get graph-clarity for LLM reasoning while keeping the exactness and operational simplicity of PostgreSQL.

---

## Value of the Approach

Moving from naive vector-similarity RAG (or raw-DDL prompting) to ontology-guided SQL Semantic RAG changes what an AI assistant can reliably own in production:

- **Exact answers, not approximations**: Counts, revenue sums, availability checks, and multi-CTE financial metrics run as formal SQL over live relational tables.
- **Consistent business logic**: Canonical metrics in the YAML ontology guarantee that "customer balance" or "active rentals" is calculated identically on every request.
- **Maintainable engineering surface**: Domain knowledge lives in a diffable, code-reviewed YAML contract rather than buried inside sprawling system prompts.
- **Lean, pragmatic infrastructure**: No secondary graph database cluster or fragile record-to-chunk ETL pipeline is required to unlock semantic reasoning over operational data.

---

## Conclusion

Classic RAG proved that pairing an LLM with retrieval is useful. Production deployments proved that **text similarity alone is not understanding**.

An LLM cannot reliably count rows from five text fragments, infer company-specific financial formulas from raw column names, or guarantee null-safe relational joins in a single unreviewed shot. Those responsibilities belong to explicit engineering layers outside the model:

- a **Minimal Modeling data model** that decomposes the domain into nodes, attributes, edges, and metrics,
- a **version-controlled schema ontology** that encodes canonical join paths, business formulas, vector-search flags, and table allowlists,
- **live schema introspection** that grounds every query in current physical DDL and sample values, and
- a **guarded, review-driven SQL state machine** that audits queries before execution and recovers deterministically within bounded loops.

When you stop asking a language model to guess the structure of your database and instead give it a formal semantic model to reason over, the assistant stops merely generating plausible prose—and starts delivering exact SQL answers you can verify, debug, and trust.

---

## Explore the Reference Implementation

If you want to inspect how this schema ontology, live introspection, SQL review loop, and read-only guard translate into production code—or run the stack locally with Docker—explore the reference implementation in this repository:

- **[Project Overview & Quick Start](https://github.com/apssouza22/production-rag/README.md)** — launch PostgreSQL and the full stack locally.
- **[Architecture Deep Dive](https://github.com/apssouza22/production-rag/docs/ARTICLE.md)** — an implementation-level walkthrough of the Text-to-SQL ontology agent alongside the broader multi-source RAG architecture.
- **[Onboarding & Project Layout](https://github.com/apssouza22/production-rag/docs/onboarding.md)** — directory structure, service endpoints, and where the ontology YAML, SQL agent, and domain modules live.
- **[Evaluation Framework](https://github.com/apssouza22/production-rag/docs/evals.md)** — how Text-to-SQL execution accuracy is benchmarked by executing generated SQL against golden reference queries in PostgreSQL.
- **Companion multi-source guides**: if you also want to see how this SQL engine composes with unstructured retrieval in the same repository, see [Hybrid Search & OpenSearch Design](https://github.com/apssouza22/production-rag/docs/opensearch-search.md) and [Dual-Level Knowledge Graph & PathRAG](https://github.com/apssouza22/production-rag/docs/knowledge-graph.md).
