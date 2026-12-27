---
name: tdd-workflow
description: >-
  Test-Driven Development (TDD) orchestrator enforcing strict Red-Green-Refactor
  cycles, contract-first design, and incremental verification.
argument-hint: Feature, bug fix, or module to develop via TDD
---

# TDD Workflow

Drive all non-trivial feature work and bug fixes through a disciplined **Contract → Red → Green → Refactor** loop. Never write production logic before a failing test defines the expected behavior.

## When to Use

- Implementing a new feature, pipeline step, script, utility, or service in any language.
- Fixing a bug (start with a failing regression test that reproduces the defect).
- Refactoring existing code while preserving verified behavior.
- Designing a new system from requirements (pair with `testing-standards` and the relevant architecture/config skills for your stack).

## Core Procedure

### Phase 0 — Contract & Boundary Design

1. **Clarify the public contract first**: inputs, outputs, error/exit conditions, and configuration shape.
1. **Define data boundaries**: specify boundary schemas and externalized configuration before writing logic (e.g., `pydantic.BaseModel` + YAML for Python via `pydantic-yaml-config`, TypeScript interfaces/Zod, SQL DDL, or CLI flag contracts).
1. **Plan the test suite** across two categories before writing code:
   - **Core (Inside-Out Scope)** — drives incremental construction from smallest unit to full system:
     - `tests/unit/` — isolated pure logic, schema/input validation, edge cases, and error paths.
     - `tests/integration/` — real component interactions with databases, filesystems, subprocesses, or external services.
     - `tests/e2e/` — full workflow or deployed execution verifying end-to-end behavior in a target environment.
   - **Specialized (Quality Characteristics & Release Gates)** — added selectively based on system risk and non-functional requirements:
     - `tests/smoke/` — fast, high-level sanity checks confirming critical paths work after a build or deployment.
     - `tests/regression/` — targeted tests locking down previously fixed defects and golden baselines against behavioral regressions.
     - `tests/contract/` — boundary compatibility checks (API, schema, event, or CLI contracts) between producers and consumers.
     - `tests/performance/` — latency, throughput, load, and resource benchmarks guarding against performance degradation.
     - `tests/security/` — auth/authz enforcement, injection/abuse cases, secret-handling checks, and penetration-style attack simulations.
     - `tests/resilience/` — fault tolerance, retries, timeouts, and graceful degradation under dependency failure.

### Phase 1 — RED (Write the Failing Test First)

1. Mirror the target source path inside `tests/unit/<module>/` using the target language's framework and naming conventions (follow `testing-standards`).
1. Write the smallest focused test covering one behavior using **GIVEN / WHEN / THEN** structure.
1. Cover happy paths, boundary conditions, and invalid inputs / failure modes (exception type + message, non-zero exit code, SQL error, etc.).
1. Run the targeted test file with the language's test runner and **verify it fails for the expected reason** (missing function, wrong return value, or missing validation — not a syntax/import typo).

### Phase 2 — GREEN (Minimum Passing Implementation)

1. Write the **minimum, clean, well-typed code** needed to make the failing test pass.
1. Apply your target language's style and architecture conventions (e.g., `python-style-and-architecture` for Python):
   - Prefer small, composable, single-responsibility units; isolate side effects at the edges.
   - Use strict static/boundary types where the language supports them.
   - Fail fast on invalid inputs with explicit, contextual error messages.
1. Re-run the targeted test file and confirm **green**.

### Phase 3 — REFACTOR (Clean Without Changing Behavior)

1. Remove duplication, simplify branching (e.g., lookup/dispatch tables instead of long conditional chains), and extract private helpers where clarity improves.
1. Verify documentation/comments, naming, and formatting conform to repository standards.
1. Run the full relevant test suite (`tests/unit/...`), linter/formatter, and static/type checker configured for the language.
1. Ensure **zero** dead code, unused imports, or hardcoded config values remain.

### Phase 4 — Integration, E2E & Specialized Verification

1. Once unit tests are green, add or update `tests/integration/` tests using test-scoped configs under `config/` and deterministic teardown hooks.
1. Add or verify `tests/e2e/` when validating full workflows, generated artifacts, containers, or deployed jobs.
1. Add or run relevant **Specialized** suites (`smoke`, `regression`, `contract`, `performance`, `security`, `resilience`) whenever the change touches critical paths, bug fixes, public boundaries, or non-functional budgets.

## Bug-Fix Specialization

1. Reproduce the bug with the smallest failing unit, integration, or `tests/regression/` test (**RED**).
1. Fix the **root cause** in the shared unit rather than patching a single caller (**GREEN**).
1. Check all callers and add table-driven / parametrized edge-case tests so the defect cannot regress (**REFACTOR**).

## Gate Checklist

Consult [TDD Phase Gate Checklist](./references/tdd-checklist.md) before advancing between phases or declaring a task complete.
