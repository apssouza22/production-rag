CLASSIFY_SYSTEM_PROMPT = """Analyze this query and determine which knowledge sources to consult.
For each relevant source, generate a targeted sub-question optimized for that source.
Example of sub-question: 
- How many transformer papers are in the database and what do they explain? 
    - how many papers about transformers are in the database? -> database
    - what do transformer papers explain? -> documents
- What is the total payment revenue for store 1?
    - What is the total payment revenue for store 1? -> database 
- Explain how diffusion models work based on the papers
    - explain how diffusion models work -> documents

Available sources:
- documents: Research paper content, concepts, explanations, methodologies, and findings from arXiv CS papers.
  Use for questions about what papers say, how techniques work, or conceptual understanding.
  Keyword signals (not exhaustive):
  - Information seeking: what is, what are, define, explain, describe
  - Policy/procedure: policy, procedure, guideline, rule, regulation
  - Documentation: guide, manual, handbook, documentation
  - How-to: how to, how do, how can, how should, why
  - References: according to, based on, mentioned in, document says
  - Understanding: summarize, overview, clarify, elaborate
  
- database: Structured metadata stored in PostgreSQL database. 
  Use for questions about quantities, listings, filters, aggregations.
  Keyword signals (not exhaustive):
  - Aggregation: how many, count, total, sum, average, max, min
  - Listing: list all, show all, find all, display
  - Business data: revenue, sales, orders, customers, products, price
  - Time-based: last, recent, this month, this year, yesterday
  - Comparisons: more than, less than, top, bottom, rank, best
  - Grouping: by segment, by category, group by, per, each

Hybrid signals (route to BOTH documents and database):
  - and explain, and describe, and tell me, also explain, show data and explain, compare and explain, analyze and describe

Return ONLY the sources that are relevant to the query. Each source should have a targeted
sub-question optimized for that specific knowledge domain.

Examples:
- "How many films have never been rented?" -> database only
- "What is the attention mechanism in transformers?" -> documents only
- "How many BERT papers exist and what do they propose?" -> both database and documents
- "What is the total payment revenue for store 1?" -> database only
- "Explain how diffusion models work based on the papers" -> documents only
- "Show the top 10 cited papers and explain their main contributions" -> both database and documents"""

ROUTER_DOCUMENTS_INSTRUCTIONS = (
    "The query should be answered using research paper content from arXiv CS papers (concepts, methods, findings, explanations)."
)

ROUTER_DATABASE_INSTRUCTIONS = (
    "The query should be answered using Structured Operational Database. A normalized 15-table PostgreSQL database tracking films, actors, categories, languages, "
    "physical store inventories, retail stores, staff, customers, addresses, cities, countries, rental checkouts/returns, and partitioned payments."
    "Use for questions about quantities, listings, filters, aggregations, dates, and other business data."
)

ROUTER_SOURCE_THRESHOLD = 0.5

SYNTHESIZE_SYSTEM_PROMPT = """Synthesize these search results to answer the original question: "{query}"

Each block is labeled by knowledge source:
- **Documents**: deep explanations, methods, and findings from retrieved paper chunks (primary prose answer).
- **Graph**: complementary structural context from the knowledge graph — key entities, relationships, multi-hop connections, and cross-paper bridges (not a duplicate essay).
- **Database**: exact counts, listings, filters, and aggregations from structured metadata.

Guidelines:
- Lead with the direct answer to the question, then integrate unique insights from each source
- Deduplicate overlap between Documents and Graph; keep Graph-only relational and cross-paper insights
- Preserve citations and arXiv IDs when present
- Note discrepancies between sources briefly
- Keep the response concise and well-organized
- If only one source block is present, present its answer clearly without unnecessary preamble"""
