# Etele's TDD Coding Skillset Catalog

A distributed, modular, and independently adjustable Agent Skill catalog designed around **Test-Driven Development (TDD)** and production-grade software engineering. Each skill replaces a slice of a monolithic prompt so that Copilot only loads what is relevant to the current task.

## Skill Map

| Skill | Role | Primary Triggers |
|---|---|---|
| [`polyglot-stack-and-architecture`](./polyglot-stack-and-architecture/SKILL.md) | **Domain & System Design** — Polyglot stack (Python, TS/JS, HTML, SQL, Shell), Supabase/MLflow/LangGraph/MCP/Docker/REST, arc42, Draw.io, Jira/GitHub Issues. | System architecture, DB modeling, ML/AI orchestration, docs |
| [`tdd-workflow`](./tdd-workflow/SKILL.md) | **Core Orchestrator** — Enforces strict Red → Green → Refactor cycles and contract-first design. | Implementing features, fixing bugs, refactoring with TDD |
| [`testing-standards`](./testing-standards/SKILL.md) | **Test Engineering** — Language-agnostic 3-tier `unit`/`integration`/`e2e` hierarchy, GIVEN/WHEN/THEN, substitution vs. call-contract spying, table-driven matrices, and deterministic teardown (Python `pytest`, Bash `bats`, TS/JS `Playwright`, SQL `pgTAP`). | Writing or reviewing tests, fixtures, mocks, test configs |
| [`uv-project-scaffolding`](./uv-project-scaffolding/SKILL.md) | **Project Bootstrap** — Standardized `src/` + `tests/` + `.documentation/` layout, pure `uv` or hybrid Conda + `uv` (GDAL/CUDA/compilers) environments, `pyproject.toml`. | Starting a new project, tool, or package from scratch |
| [`pydantic-yaml-config`](./pydantic-yaml-config/SKILL.md) | **Config & Data Contracts** — YAML-driven configuration, `pydantic.BaseModel`, `@field_validator`, `StrEnum` deterministic schemas. | Designing schemas, YAML configs, LLM structured outputs |
| [`python-style-and-architecture`](./python-style-and-architecture/SKILL.md) | **Code Craftsmanship** — Functional pipelines, justified OOP, Python 3.12+ typing, strict 95-char Google docstrings, fail-fast logging, dispatch catalogs. | Writing or refactoring Python modules and functions |

## How the Skills Compose

```mermaid
flowchart TD
    TDD[tdd-workflow] --> TEST[testing-standards]
    TDD --> SCHEMA[pydantic-yaml-config]
    TDD --> STYLE[python-style-and-architecture]
    SCAFFOLD[uv-project-scaffolding] --> SCHEMA
    SCAFFOLD --> TEST
    ARCH[polyglot-stack-and-architecture] --> TDD
    ARCH --> SCAFFOLD
```

## Enabling Discovery in VS Code

VS Code automatically discovers project-level skills placed under `.github/skills/<skill-name>/SKILL.md` (as well as `.agents/skills/` and `.claude/skills/`).

Each skill is automatically loaded when relevant and available as a `/skill-name` slash command within the workspace.

## Adjusting or Extending the Catalog

- **Tune a single concern**: Edit only the relevant skill's `SKILL.md` or its `references/` file without touching unrelated rules.

- **Swap templates**: Update files in any skill's `assets/` folder to change default boilerplate.

- **Add a new domain skill**: Create `.github/skills/<new-skill-name>/SKILL.md` with matching `name:` frontmatter and a keyword-rich `description:`.

- **Disable a skill temporarily**: Edit that skill's `SKILL.md` file under `.github/skills/<skill-name>/`—there is no separate disable-list file. Add `disable-model-invocation: true` to its YAML frontmatter to prevent automatic loading while keeping manual `/skill-name` invocation available. For example, to disable `tdd-workflow`, edit `.github/skills/tdd-workflow/SKILL.md`:

  ```yaml
  ---
  name: tdd-workflow
  description: Test-Driven Development workflow
  ...
  disable-model-invocation: true
  ---
  ```

  To re-enable automatic loading, remove the setting or change it to `false`. To disable multiple skills, make the same change in each skill's `SKILL.md`.
