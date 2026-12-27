---
name: python-style-and-architecture
description: >-
  Python coding style, modular architecture, typing, docstring specification,
  error handling, and logging standards modeled on production validation
  pipelines. Use when writing, reviewing, or refactoring Python modules,
  functions, classes, docstrings, or pipeline orchestration.
argument-hint: Python module or function to implement or review
---

# Python Style & Architecture

Write clean, type-safe, functionally composed Python with strict separation between data contracts (`schema/`) and procedural logic.

## When to Use

- Implementing or refactoring Python modules, pipeline stages, or utilities.
- Formatting docstrings, type annotations, imports, or error handling.
- Organizing multilayered packages (`operation/`, `steps/`, `utils/`, `messages/`, `network/`).

## Core Principles

1. **Functional Pipelines First, Justified OOP**:
   - Prefer module-level pure functions and procedural `run(...)` orchestrators.
   - Use classes only for Pydantic `BaseModel` data contracts or stateful external clients (e.g., API/MLflow/Databricks wrappers). Never use a class merely as a function namespace.
   - Procedural modules may import schemas and other procedural modules; keep `__init__.py` empty.
1. **Modern Python 3.10+ Type Annotations**:
   - Annotate **every** function parameter and return type explicitly.
   - Use `str | None`, `str | Path`, `list[int]`, `dict[str, Any]` — never legacy `Optional` or `List`/`Dict`.
   - Prefer `pathlib.Path` over raw strings for filesystem paths.
1. **Strict Sub-95-Character Google Docstrings**:
   - Required on every function: one-line summary, optional 2–3 line detailed block, `Args:`, and `Returns:` (or `None.`), all lines under 95 characters, every section terminated with `.`.
   - Full specification and examples: [Docstring Specification](./references/docstring-spec.md).
1. **Fail-Fast Validation & Context-Preserving Errors**:
   - Validate inputs explicitly at function/CLI entry points and raise typed errors (`ValueError`, `argparse.ArgumentTypeError`).
   - Re-raise wrapped exceptions with `from e` and actionable context (`raise RuntimeError(f"Error at <fn>(): got\n{e}") from e`).
   - Log errors with a structured logger (`get_logger(...)`) instead of `print()`.
1. **Clean Naming & Import Discipline**:
   - `snake_case` files and functions; `_leading_underscore` for module-private helpers; `PascalCase` classes; `UPPER_SNAKE_CASE` constants only when truly static (prefer YAML config).
   - Group imports: standard library → third-party → internal (blank line between groups). Use concise module aliases for procedural orchestrators (e.g., `import pkg.shallow as shallow`).
1. **Signature Patterns**:
   - **Dispatch / Conversion Catalog**: Use `dict[type, Callable]` lookup tables instead of long `if/elif isinstance(...)` chains, raising `ValueError` on unsupported types.
   - **Bounded Retries**: Wrap flaky external calls in bounded retry loops with attempt logging and explicit timing.
   - Detailed patterns: [Architecture Patterns](./references/architecture-patterns.md).
