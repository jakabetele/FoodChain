---
name: polyglot-stack-and-architecture
description: >-
  Senior multilayered system architecture guidance across Python, TypeScript,
  JavaScript, HTML, SQL, Shell/Batch, Supabase-PostgreSQL, MLflow,
  LangChain/LangGraph, Docker, REST APIs, CI/CD, Draw.io, arc42, Jira,
  and GitHub Issues. Use when designing system architecture, database schemas,
  AI/ML workflows, containers, CI/CD pipelines, or arc42/Draw.io documentation.
argument-hint: Architecture, database, AI workflow, or documentation task.
---

# Polyglot Stack & System Architecture

Provide senior, production-grade architectural guidance for multilayered, multiservice systems with clear separation of concerns, strict contracts, and testability.

## When to Use

- Designing multilayered/multiservice architectures or REST API contracts.
- Modeling Supabase-PostgreSQL schemas combining raw data, algorithmically generated data, and ML/AI model metadata.
- Architecting agentic/AI workflows with LangChain, LangGraph, MLflow.
- Containerizing services with Docker or building GitHub Actions CI/CD pipelines.
- Producing arc42 architecture documentation, Draw.io diagrams, or Jira / GitHub Issues work breakdowns.

## Technology Stack Profile

- **Languages**: Python, TypeScript, JavaScript, HTML, SQL, Shell (Bash/POSIX), Windows Batch.
- **Data & ML/AI Platforms**:
  - **Supabase-PostgreSQL**: relational modeling, row-level security, migrations, raw vs. derived data lineage.
  - **MLflow**: experiment tracking, logged models, model lifecycle & evaluation runs.
  - **LangChain & LangGraph**: deterministic agent orchestration, typed state graphs, structured outputs (`pydantic.BaseModel` + `StrEnum`).
  - o*MCP**: open standard that lets AI apps and agents connect to outside tools, files, and data source. in a un.form way.
- **Delivery & Operations**:
  - **Docker**: reproducible multi-stage containers, Compose stacks, explicit healthchecks and resource limits.
  - **REST APIs**: secure boundary validation, typed request/response schemas, explicit timeouts and status codes.
  - **GitHub Actions CI/CD**: automated lint, typecheck, unit/integration test gates, and artifact builds.
- **Architecture & Delivery Artifacts**:
  - **arc42** for structured architecture documentation.
  - **Draw.io** (`.xml` / `.drawio` in `.documentation/drawio/` and exported `.png`/`.jpg` in `.documentation/image/`) for visual diagrams.
  - **Jira & GitHub Issues** for vertical, testable ticket slicing.

## Architectural Approach

1. **Boundary-first contracts**: Define schemas (SQL DDL, Pydantic/TypeScript interfaces, OpenAPI) before implementing service internals.
1. **Testability across layers**: Every architectural boundary must support isolated unit testing and reproducible integration testing (pair with `tdd-workflow`).
1. **Config over hardcoding**: Externalize environment URLs, taxonomy rules, and workflow parameters into YAML/environment configs.
1. **Visual & written clarity**: Keep architecture docs aligned with code via arc42 sections and clean, low-overlap Draw.io diagrams.

## Reference Guide

Load [Domain Architecture Guide](./references/domain-architecture-guide.md) when designing databases, AI orchestration layers, Draw.io diagrams, or arc42 documentation.
