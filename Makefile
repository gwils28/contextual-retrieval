.PHONY: test lint course course-check

test:
	uv run pytest -q

lint:
	uv run ruff check src tests armor-gestion

# Bilingual course: sources in course/src/{en,fr}, generated output in course/{en,fr}.
# course-check: every file exists in both languages and the twin notebooks share their code.
# course: executes every notebook in both languages, then checks the generated folders.
course-check:
	uv run python -m ragbench.course check

course: course-check
	uv run python -m ragbench.course build

.PHONY: b2-data b2-plain b2-contextualize b2-contextual b2-report b2-analysis b2
b2-data:
	uv run python -m ragbench.b2 data

b2-plain: b2-data
	uv run python -m ragbench.b2 run --variant plain

# The last step unloads the LLM (same as `ollama stop`): on an 8 GB GPU, the embedder of
# b2-contextual runs out of memory while Ollama keeps the model resident.
b2-contextualize: b2-data
	uv run python -m ragbench.b2 contextualize --strategy naive
	uv run python -m ragbench.b2 contextualize --strategy table_aware
	curl -sf http://127.0.0.1:11434/api/generate -d '{"model": "qwen2.5:7b-instruct", "keep_alive": 0}' >/dev/null

b2-contextual: b2-data
	uv run python -m ragbench.b2 run --variant contextual

b2-report:
	uv run python -m ragbench.b2 report

b2-analysis:
	uv run python -m ragbench.b2 analyze

# Full Block 2: needs a running Ollama server for the contextualization step.
b2: b2-plain b2-contextualize b2-contextual b2-report b2-analysis

.PHONY: b3-questions
b3-questions:
	uv run python -m ragbench.b3 questions

# Freezes the cascade threshold from the development questions; refuses to overwrite it.
.PHONY: b3-threshold
b3-threshold:
	uv run python -m ragbench.b3 threshold

# Development questions only: prompt design (configs/b3_system_protocol.yaml, data.development).
# Retrieval runs first and frees the GPU before the LLM is loaded (8 GB GPU).
.PHONY: b3-dev
b3-dev:
	uv run python -m ragbench.b3 retrieve --role development
	uv run python -m ragbench.b3 generate --system oracle_context --role development
	uv run python -m ragbench.b3 generate --system fixed --role development
	uv run python -m ragbench.b3 generate --system agentic --role development
	uv run python -m ragbench.b3 cascade --role development
	uv run python -m ragbench.b3 summary --role development

# Evaluation questions: run ONCE, after the freeze (configs/b3_system_protocol.yaml).
.PHONY: b3-eval b3-report b3
b3-eval:
	uv run python -m ragbench.b3 retrieve --role evaluation
	uv run python -m ragbench.b3 generate --system oracle_context --role evaluation
	uv run python -m ragbench.b3 generate --system fixed --role evaluation
	uv run python -m ragbench.b3 generate --system agentic --role evaluation
	uv run python -m ragbench.b3 cascade --role evaluation

# Protocol tables (CI, paired tests, strata, layer economics) from the saved per-question rows.
b3-report:
	uv run python -m ragbench.b3 report --role evaluation

# Full Block 3: needs a running Ollama server.
b3: b3-eval b3-report

# Block 4: process-level metrics of the Block 3 agent, from its recorded traces (no LLM call).
.PHONY: b4
b4:
	uv run python -m ragbench.b4 process

# L2 (configs/l2_poc_protocol.yaml). Development: the Block 3 development questions.
# Targets that call the Claude API read the key from .env (uv --env-file); the report never
# calls a model: it replays the stored rows.
.PHONY: l2-questions l2-dev-qwen l2-pilot l2-dev-sonnet l2-cost l2-dev l2-retrieve l2-live l2
l2-questions:
	uv run python -m ragbench.l2 questions

l2-dev-qwen:
	uv run python -m ragbench.l2 generate --generator qwen --role development

# Pilot: 10 development questions at each effort; the full development runs resume after them.
l2-pilot:
	uv run --env-file .env python -m ragbench.l2 generate --generator sonnet --effort low --role development --limit 10
	uv run --env-file .env python -m ragbench.l2 generate --generator sonnet --effort medium --role development --limit 10
	uv run python -m ragbench.l2 cost

# EFFORT=low|medium, fixed at both efforts first (protocol development.effort), then the agent.
l2-dev-sonnet:
	uv run --env-file .env python -m ragbench.l2 generate --generator sonnet --effort low --role development
	uv run --env-file .env python -m ragbench.l2 generate --generator sonnet --effort medium --role development
	uv run python -m ragbench.l2 cost

l2-cost:
	uv run python -m ragbench.l2 cost

l2-dev:
	uv run python -m ragbench.l2 summary --role development

# Evaluation: run ONCE, after the regeneration prompt and the effort are frozen.
l2-retrieve:
	uv run python -m ragbench.l2 retrieve --role evaluation

l2-live: l2-retrieve
	uv run python -m ragbench.l2 generate --generator qwen --role evaluation
	uv run --env-file .env python -m ragbench.l2 generate --generator sonnet --effort $(EFFORT) --role evaluation
	uv run --env-file .env python -m ragbench.l2 generate --generator sonnet --effort $(EFFORT) --system agentic --role evaluation

l2:
	uv run python -m ragbench.l2 report --role evaluation

# Armor Gestion (armor-gestion/, protocol armor-gestion/configs/protocol.yaml).
# EDGAR access needs SEC_USER_AGENT in .env. Downloads and parses are idempotent.
.PHONY: armor-select armor-corpus armor-parse armor-align armor-questions
armor-select:
	uv run --env-file .env python -m armor.corpus select

armor-corpus:
	uv run --env-file .env python -m armor.corpus fetch
	uv run python -m armor.corpus render
	uv run python -m armor.corpus manifest

armor-parse: armor-corpus
	uv run python -m armor.parse

armor-align: armor-parse
	uv run python -m armor.align

armor-questions: armor-align
	uv run python -m armor.questions

.PHONY: armor-stack armor-chunk armor-contexts armor-index armor-timing armor-contexts-study armor-retrieve-dev armor-gate armor-gen-dev armor-api
COMPOSE = docker compose -f armor-gestion/docker-compose.yml

armor-stack:
	$(COMPOSE) up -d postgres opensearch

armor-chunk:
	uv run python -m armor.chunk

# Not needed since amendment A3 (about 14 h for both chunkings); resumable.
armor-contexts: armor-chunk
	$(COMPOSE) --profile ingest up -d ollama
	uv run python -m armor.contextual
	$(COMPOSE) --profile ingest stop ollama

armor-index: armor-stack
	uv run python -m armor.index build

# Reranker time budget: 20 development questions, no score computed (amendment A3).
armor-timing:
	uv run python -m armor.retrieve timing

# Exploratory (amendment A3): plain text, header, header + LLM context on 7 filings.
armor-contexts-study:
	uv run python -m armor.contexts_study

# Retrieval development: all 825 development questions, both chunkings, both scopes.
armor-retrieve-dev:
	uv run python -m armor.retrieve run --role development
	uv run python -m armor.retrieve summary --role development

# CI retrieval gate on the frozen fixture (what GitHub Actions runs).
armor-gate:
	uv run python -m armor.ci_gate check

# Generator and agent development: 100-question sample, Claude API (cap 35 USD).
armor-gen-dev:
	uv run --env-file .env python -m armor.generate run --role development --system fixed --strategy $(STRATEGY)
	uv run --env-file .env python -m armor.generate run --role development --system agentic --strategy $(STRATEGY)
	uv run python -m armor.generate summary --role development

# Guardrail, scores and summary from the stored development answers (no API call).
.PHONY: armor-rescore-dev
armor-rescore-dev:
	uv run python -m armor.generate rescore --role development --strategy $(STRATEGY)
	uv run python -m armor.generate summary --role development

# Single evaluation run (paid API calls, about 8 USD). Refuses to start when a run is stored.
.PHONY: armor-eval-live armor-report armor-latency
armor-eval-live:
	test ! -e armor-gestion/results/evaluation
	uv run python -m armor.retrieve run --role evaluation
	uv run python -m armor.retrieve summary --role evaluation
	uv run --env-file .env python -m armor.generate run --role evaluation --system fixed --strategy naive
	uv run --env-file .env python -m armor.generate run --role evaluation --system agentic --strategy naive

# Tables and tests from the stored runs, development and evaluation (no API call).
armor-report:
	for role in development evaluation; do \
		uv run python -m armor.retrieve summary --role $$role && \
		uv run python -m armor.generate summary --role $$role && \
		uv run python -m armor.report stats --role $$role || exit 1; done

# End-to-end latency on 100 development questions; needs a running `make armor-api` (paid).
armor-latency:
	uv run python -m armor.report latency

armor-api:
	uv run --env-file .env uvicorn armor.service:app --port 8090
