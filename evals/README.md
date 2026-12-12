# Evals

Evaluation frameworks for the API, integrated with the main project. For architecture and design rationale, see [docs/evals.md](../docs/evals.md). For commands and env vars, continue below.

- **example_eval** — minimal, dependency-free example using the shared eval infrastructure
- **live_req_evals** — scores Langfuse traces with LLM-as-judge metrics
- **texttosql_evals** — execution-accuracy evaluation for `TextToSQLService` against Pagila gold SQL
- **experiments** — self-contained retrieval eval: ingests local PDFs, generates its own question set, retrieves in-process, and scores with Ragas or Decisions judges

Evals share the root virtualenv and `.env` file. Import from `src` the same way tests do (e.g. `from src.domain.search.factory import make_rerank_search_service`), and use the `evals.*` package namespace for eval code (e.g. `from evals.live_req_evals.config import get_settings`).

## Minimal example

`example_eval` demonstrates an inline dataset, a deterministic exact-match metric, the shared evaluator, and unified report generation:

```bash
uv run python -m evals.example_eval.main
```

It runs without API keys or external services.

## Prerequisites

1. The main RAG API is running with Langfuse tracing enabled (`LANGFUSE__*` in the root `.env`)
2. You have sent at least one query that produced an unscored trace in [Langfuse Cloud](https://cloud.langfuse.com)
3. An OpenAI API key for the judge LLM

## Setup

From the repo root:

```bash
cp .env.example .env
uv sync
```

Configure eval-related variables in the root `.env` (see `.env.example`):

| Variable | Description |
|----------|-------------|
| `LANGFUSE_PUBLIC_KEY` | Langfuse public key (same project as the RAG API) |
| `LANGFUSE_SECRET_KEY` | Langfuse secret key |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` or `https://us.cloud.langfuse.com` |
| `EVALUATION_LLM` | Judge model (default: `gpt-6-luna`) |
| `EVALUATION_API_KEY` | API key for the judge LLM (falls back to `OPENAI_API_KEY`) |
| `EVALUATION_BASE_URL` | OpenAI-compatible endpoint (default: `https://api.openai.com/v1`) |
| `EVALUATION_SLEEP_TIME` | Seconds to wait between traces (default: `10`) |

## Usage

From the repo root:

```bash
make eval-quick      # run with defaults
make eval            # interactive mode
make eval-no-report  # skip JSON report
```

Or directly:

```bash
uv run python -m evals.live_req_evals.main --quick
uv run python -m evals.live_req_evals.main --interactive
uv run python -m evals.live_req_evals.main --no-report
```

## Metrics

Metric prompts live in `evals/live_req_evals/metrics/prompts/`. Add a new `.md` file and it is discovered automatically:

- `relevancy`
- `helpfulness`
- `conciseness`
- `hallucination`
- `toxicity`

Reports are written to `evals/reports/`.

## Text-to-SQL execution accuracy (`texttosql_evals`)

Evaluates whether `TextToSQLService` returns the same SQL **result rows** as reference queries on the Pagila sample database. For each item, the harness calls `make_text_to_sql_service()` in-process, executes the agent’s last SQL query and the gold `reference_sql`, and scores deterministic `execution_accuracy`.

### Prerequisites

1. Postgres with Pagila loaded (`make start`, then `make pagila-db` if needed)
2. `TEXT_TO_SQL__DATABASE_URL` reachable from the host running the eval (use `localhost` when not inside Docker)
3. `OPENAI_API_KEY` for the text-to-SQL agent model

### Dataset format

```json
[
  {
    "id": "film_count",
    "user_input": "How many films are in the database?",
    "reference_sql": "SELECT COUNT(*) FROM film"
  }
]
```

`reference` answer strings are **not** required; gold results are computed by executing `reference_sql` at eval time.

### Configuration

| Variable | Description |
|----------|-------------|
| `TEXT_TO_SQL_EVAL_DATASET_PATH` | JSON file (default: `evals/texttosql_evals/queries.json`) |
| `TEXT_TO_SQL_EVAL_MODEL` | Optional override for the agent model |
| `TEXT_TO_SQL_EVAL_ITEM_DELAY_SECONDS` | Delay between samples (default: `0`) |

### Usage

```bash
make texttosql-eval
make texttosql-eval-no-report
uv run python -m evals.texttosql_evals.main --quick
```

Reports use `run_type` `texttosql_evaluation` in the unified schema.

## Local-PDF retrieval evaluation (`experiments`)

A single command that takes the PDFs in `evals/experiments/data/arxiv_pdfs/` from raw files to retrieval metric scores. It does not need the HTTP API — it builds the same `rerank_search_service` stack in-process and brings its own corpus and question set.

1. Counts chunks in OpenSearch for the experiment's ingestion partition. If any exist, ingestion is skipped.
2. Otherwise `ExperimentIngestor` (`evals/experiments/ingestion.py`) loads metadata for local PDFs via `ArxivIngestionService`, then runs `parse_pdfs_to_markdown` → `persist_papers` → `index_papers_hybrid` for the experiment `ingestion_name`. Use `make experiment-eval-fresh` (or `--force-ingest`) to re-index when chunks already exist.
3. Generates question/reference pairs from the indexed chunks with the judge model and caches them to `evals/experiments/generated_queries.json`.
4. For each question, retrieves contexts with `rerank_search_service.search` and generates an answer from those contexts.
5. Scores every sample with retrieval-focused metrics (`context_relevance`, `context_utilization`, `context_precision`, `context_recall`) and writes a unified report. Judge implementation is `EXPERIMENT_JUDGE_BACKEND` (`decisions` recommended to match production grading; `ragas` for Ragas v2 parity).

Everything is scoped to a dedicated ingestion partition (default `evals-experiments`), which the CLI exports as `OPENSEARCH__INGESTION_NAME` so indexing and retrieval filter on the same value. Experiment chunks therefore stay out of your production or dev partitions.

### Prerequisites

1. OpenSearch and PostgreSQL are running (`make start` from the repo root)
2. `JINA_API_KEY` for embeddings and reranking
3. An OpenAI API key for question generation, answer generation, and the Ragas judges
4. Network access to the arXiv API — paper metadata is fetched by filename stem (e.g. `2609.21059v1.pdf`)

### Configuration

Settings load from [`evals/experiments/data/settings/experiment-config.json`](../evals/experiments/data/settings/experiment-config.json) by default. The file has four sections:

| Section | Purpose |
|---------|---------|
| `pdf_parser` | Docling PDF parser limits (`max_pages`, `do_ocr`, …) — applied as `PDF_PARSER__*` env vars before ingestion |
| `chunking` | Chunk size, overlap, contextualization — applied as `CHUNKING__*` before indexing |
| `query` | Retrieval knobs for `rerank_search_service` (`use_hybrid`, `rerank_enabled`, `rerank_model`, `rerank_candidate_multiplier`) |
| `experiment` | Judge model, ingestion partition, PDF directory, query cache paths, question counts, `experiment_top_k`, `retrieval_mode` (`rrf` or `kg`) |

Merge order for the `experiment` section: defaults → JSON → environment variables. API keys (`OPENAI_API_KEY`, `EVALUATION_API_KEY`) stay in the root `.env`, not in the JSON file.

Pass a different file with `--settings` (path relative to the repo root unless absolute):

```bash
uv run python -m evals.experiments.main --settings evals/experiments/data/settings/my-variant.json
make experiment-eval EXPERIMENT_SETTINGS=evals/experiments/data/settings/my-variant.json
```

Environment variables still override individual fields when set:

| Variable | Description |
|----------|-------------|
| `EXPERIMENT_INGESTION_NAME` | OpenSearch partition for the experiment (default: `evals-experiments`) |
| `EXPERIMENT_PDFS_DIR` | Directory of PDFs to ingest (default: `evals/experiments/arxiv_pdfs`) |
| `EXPERIMENT_QUERIES_PATH` | Cache file for generated questions (default: `evals/experiments/generated_queries.json`) |
| `EXPERIMENT_QUESTIONS_PER_PAPER` | Questions generated per paper (default: `4`) |
| `EXPERIMENT_CHUNKS_PER_PAPER` | Chunks shown to the generator per paper (default: `12`) |
| `EXPERIMENT_TOP_K` | Contexts retrieved per query (default: `5`) |
| `EXPERIMENT_RETRIEVAL_MODE` | `rrf` (hybrid + optional Jina rerank) or `kg` / `pathrag` (dual-level graph retrieval; sets `KG__ENABLED=true` automatically, and `KG__PATH_RETRIEVAL_ENABLED=true` for `pathrag`) |
| `EXPERIMENT_JUDGE_BACKEND` | `decisions` (recommended) or `ragas` for the four retrieval judges |

### Usage

```bash
make experiment-eval         # skips ingestion and reuses cached questions when possible
make experiment-eval-fresh   # --force-ingest only; reuse cached questions (add --regenerate-queries to the uv run command to rebuild them)

uv run python -m evals.experiments.main --ingestion-name my-experiment
uv run python -m evals.experiments.main --no-report
```

Because the same model writes both the questions and the answers, absolute scores skew high. Use them to compare retrieval configurations across runs rather than as a quality bar.

## How live_req_evals works

1. Fetches unscored Langfuse traces from the last 24 hours
2. Extracts `query` and `answer` from each trace (supports RAG API and LangGraph trace formats)
3. Scores each trace against every metric using the configured judge LLM
4. Pushes scores back to Langfuse
5. Optionally writes a unified JSON report

## Unified evaluator

`evals.core.evaluator.Evaluator` is the only metric execution loop. It accepts any shared `Dataset` and `Metric` implementations and returns an `EvaluationResponse` without knowing about report formats or providers.

The trace and RAG runners configure datasets, metrics, and integrations, then pass the evaluator response to the shared report builder. Langfuse experiments keep their SDK orchestration and adapt `ExperimentResult` into the same `EvaluationResponse` before report generation.

## Unified reports

All execution paths emit the same versioned schema:

- `schema_version`, `timestamp`, and `run_type`
- evaluation model and dataset source/location
- total, evaluated, successful, and failed item counts
- per-metric success/failure counts and average scores
- normalized item previews, metadata, and metric results
- runner-specific details under `metadata`

Files are written to `evals/reports/evaluation_report_<run_type>_<timestamp>.json` when the runner uses `FileReportPublisher`. Experiment runs use `evaluation_report_experiment_evaluation_<rrf|kg>_<timestamp>.json` and record `retrieval_mode` under `metadata.retrieval` plus per-item `metadata`. Pass `NullReportPublisher` (or `make_report_publisher(enabled=False)`) to skip disk output; CLIs map `--no-report` to the no-op publisher.

## Tests

From the repo root:

```bash
uv run pytest tests/evals/ -q
```

Evals tests are also included when running `make test`.
