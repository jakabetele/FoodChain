# Domain Architecture Guide

## 1. Multilayered Database Design (Supabase-PostgreSQL)

When designing schemas that combine raw inputs, algorithmically generated outputs, and ML/AI model lifecycle metadata:

- **Separate lineage clearly**: Distinguish raw ingestion tables, derived/algorithmic tables, and model/run registry tables (via schema namespaces or explicit prefixes + foreign keys).
- **Traceability**: Every algorithmically generated record must reference its source record ID, `model_version` / `run_id`, and `time_create` timestamp (UTC) as well as `date_create` ('YYYY-MM-DD' format text).
- **Schema as code**: Keep table definitions in versioned YAML files in git, one file per table, applied with forward-only SQL. There are no down migrations.
- **Security**: Enforce Row-Level Security (RLS) and least-privilege roles at the database boundary; never store secrets in migrations or seed files.

## 2. AI & Agent Orchestration (LangChain, LangGraph, MLflow, n8n)

- **Low-level stateful reasoning → LangGraph**: Use typed state objects, isolated node functions, and deterministic `BaseModel` + `StrEnum` structured outputs.
- **High-level business/event glue → n8n**: Use for webhook triggers, scheduled orchestrations, and cross-service integrations; keep complex domain logic in tested Python/TS services called over REST.
- **Lifecycle & Evaluation → MLflow**: Track prompts, configs, metrics, and logged model versions per run so evaluation pipelines remain reproducible.

## 3. Code-Structure & Architecture Visualization (Draw.io)

- Store editable source XML/diagrams in `.documentation/drawio/` and rendered exports (`.png`/`.jpg`) in `.documentation/image/`.
- Preserve true hierarchical nesting (directories → files → classes/functions as nested containers/leaves).
- Differentiate file/component types consistently (e.g., VS Code color palette and clear symbols).
- Keep edges clean and readable (semi-transparent neutral gray, orthogonal/routed paths minimizing edge-edge and edge-leaf crossings).

## 4. Documentation (arc42) & Work Tracking (Jira / GitHub Issues)

- Organize architecture docs around the **arc42** structure (Context & Scope, Building Block View, Runtime View, Deployment View, Cross-Cutting Concepts, Architecture Decisions).
- Slice Jira / GitHub Issues vertically so each ticket has:
  1. Clear scope and acceptance criteria.
  1. Explicit contract/schema changes.
  1. Verifiable TDD test expectations (unit / integration / e2e).
