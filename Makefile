.PHONY: help start stop restart status logs health setup format lint test test-cov clean pagila-db \
	eval eval-quick eval-no-report rag-eval rag-eval-no-report texttosql-eval texttosql-eval-no-report \
	experiment-eval experiment-eval-fresh kg-index

# Default target
help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

# Service management
start: ## Start all services
	docker compose up --build -d

stop: ## Stop all services
	docker compose down

restart: ## Restart all services
	docker compose restart

status: ## Show service status
	docker compose ps

logs: ## Show service logs
	docker compose logs -f

# Health checks
health: ## Check all services health
	@echo "Checking service health..."
	@curl -s http://localhost:8000/health | jq . || echo "API not responding"
	@curl -s http://localhost:9200/_cluster/health | jq . || echo "OpenSearch not responding"
	@curl -s http://localhost:7771/health || echo "Airflow not responding"

pagila-db: ## Create and load Pagila into running Postgres (for volumes created before compose init)
	@docker exec rag-postgres psql -U rag_user -d rag_db -tc "SELECT 1 FROM pg_database WHERE datname = 'pagila'" | grep -q 1 \
		|| docker exec rag-postgres psql -U rag_user -d rag_db -c "CREATE DATABASE pagila;"
	docker exec -i rag-postgres psql -U rag_user -d pagila < src/agents/texttosql/pagila.sql

# Development
setup: ## Install Python dependencies
	uv sync

format: ## Format code
	uv run ruff format

lint: ## Lint and type check
	uv run ruff check --fix
	uv run mypy src/

test: ## Run tests
	uv run pytest

test-cov: ## Run tests with coverage
	uv run pytest --cov=src --cov-report=html

# Evaluations (uses root .env)
eval: ## Run Langfuse trace evaluation (interactive)
	uv run python -m evals.live_req_evals.main --interactive

eval-quick: ## Run Langfuse trace evaluation with defaults
	uv run python -m evals.live_req_evals.main --quick

eval-no-report: ## Run Langfuse trace evaluation without JSON report
	uv run python -m evals.live_req_evals.main --no-report

rag-eval: ## Run Ragas retrieval evaluation
	uv run python -m evals.rag_evals.main --quick

rag-eval-no-report: ## Run Ragas retrieval evaluation without JSON report
	uv run python -m evals.rag_evals.main --quick --no-report

rag-eval-experiment: ## Run Ragas eval as a Langfuse experiment
	uv run python -m evals.rag_evals.main --langfuse-experiment --quick

rag-eval-experiment-no-report: ## Run Langfuse experiment without local JSON report
	uv run python -m evals.rag_evals.main --langfuse-experiment --quick --no-report

texttosql-eval: ## Run text-to-SQL execution-accuracy evaluation (Pagila + OpenAI)
	uv run python -m evals.texttosql_evals.main --quick

texttosql-eval-no-report: ## Run text-to-SQL eval without JSON report
	uv run python -m evals.texttosql_evals.main --quick --no-report

experiment-eval: ## Ingest evals/experiments/arxiv_pdfs (if needed) and run the Ragas experiment
	uv run python -m evals.experiments.main --settings $(or $(EXPERIMENT_SETTINGS),evals/experiments/data/settings/experiment-config.json)

experiment-eval-fresh: ## Same as experiment-eval, but force re-ingestion (reuse cached questions if present)
	uv run python -m evals.experiments.main --force-ingest --settings $(or $(EXPERIMENT_SETTINGS),evals/experiments/data/settings/experiment-config.json)

kg-index: ## Build KG for comma-separated DOCUMENT_IDS (ARXIV_IDS accepted as env alias; requires KG__ENABLED=true)
	@test -n "$(DOCUMENT_IDS)$(ARXIV_IDS)" || (echo "Usage: make kg-index DOCUMENT_IDS=id1,id2 [REPLACE=1]  (or ARXIV_IDS=...)" && exit 1)
	uv run python -m src.domain.kg.cli index --document-ids "$(or $(DOCUMENT_IDS),$(ARXIV_IDS))" $(if $(REPLACE),--replace,)

# Cleanup
clean: ## Clean up everything
	docker compose down -v
	docker system prune -f