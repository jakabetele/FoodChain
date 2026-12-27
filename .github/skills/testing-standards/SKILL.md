---
name: testing-standards
description: >-
  Language-agnostic testing architecture and style guide covering 3-tier
  unit/integration/e2e test structure, GIVEN/WHEN/THEN layout, substitution
  vs. call-contract spying rules, table-driven matrices, and deterministic
  teardown across Python (pytest), Bash (bats), TypeScript/JS (Playwright for
  browser E2E, node:test for unit), SQL (pgTAP), PowerShell/Batch (Pester),
  and other languages. Use when writing, structuring, or reviewing tests,
  fixtures, mocks, or test configs.
argument-hint: Module, script, or test suite to write or review
---

# Testing Standards

Apply these standards to every test suite written in TDD or test-maintenance workflows, regardless of programming language. The **testing logic, hierarchy, and role in development remain constant**; only the test runner and idioms adapt to the target language.

## When to Use

- Writing unit, integration, or end-to-end tests in any language.
- Choosing the standard testing framework for a target language or runtime.
- Creating test fixtures, setup/teardown hooks, test-scoped configs, or mocks/stubs.
- Reviewing tests for isolation, determinism, GIVEN/WHEN/THEN clarity, and proper teardown.

## Language-to-Framework Matrix

Select the idiomatic framework for the target language and apply the same core rules below:

| Language / Runtime | Chosen Framework | Substitution (Fakes / Stubs) | Call-Contract Spying |
|---|---|---|---|
| **Python** | `pytest` | `monkeypatch` (never `unittest.mock.patch`) | `mocker` (`pytest-mock`) |
| **Bash / POSIX Shell** | **Bats** (`bats-core` + `bats-assert` / `bats-file`) | `PATH` shims, local function overrides, exported env vars | Call-log shim scripts asserting args/count |
| **TypeScript / JavaScript (browser E2E)** | **Playwright** (`@playwright/test`) | `page.route()` network fakes, `page.clock`, `context.addInitScript()`, `storageState` | `page.waitForRequest()`, requests recorded in a `page.route()` handler |
| **TypeScript / JavaScript (unit & component)** | **Node test runner** (`node:test` + `node:assert/strict`) *(or the repo's existing runner)* | Dependency injection, local fakes, module mocks passed to the loader, `t.mock.method()` | `mock.fn()` / `t.mock.method()` with `.mock.calls` |
| **SQL (PostgreSQL / Supabase)** | **pgTAP** *(or `pytest` + transactional rollback)* | Seed fixtures inside a transaction | Trigger / audit table assertions |
| **Other languages** | Ecosystem standard (Go `testing`, Rust `cargo test`, JUnit 5, xUnit) | Interface fakes / DI / env overrides | Explicit spy / mock assertions |

If a repository already standardizes on a compatible runner, follow the repo's runner while preserving every tier and design rule in this skill.

## Test Hierarchy (Core & Specialized)

Organize tests into two categories under `tests/`, mirroring the source directory structure (`src/`, `scripts/`, `sql/`, etc.):

```text
tests/
├── <shared_setup>                    # Suite-level shared fixtures/helpers (e.g., conftest.py, test_helper.bash)
├── unit/                             # [Core] Isolated, fast, local resources only, zero inter-test deps
│   └── <module>/
│       ├── config/                   # Optional unit-test-specific configs/inputs
│       └── <test_file>               # e.g., test_<file>.py, <script>.bats, <file>.test.cjs
├── integration/                      # [Core] Real component interactions & external deps, isolated per test
│   ├── <shared_setup>                # Setup/teardown hooks with guaranteed cleanup
│   └── <module>/
│       ├── config/
│       │   └── <test_name>/          # Named after the test file that consumes it
│       └── <test_file>
├── e2e/                              # [Core] Full-system verification (CLI outputs, artifacts, containers, deployed jobs, or browser flows)
│   └── <module>/
│       └── <test_file>               # e.g., test_<flow>.py, <flow>.spec.ts (Playwright)
└── <specialized>/                    # [Specialized] Optional, added per system risk: smoke/, regression/, contract/, performance/, security/, resilience/
```

### Tier Rules

- **Core (Inside-Out Scope)**:
  - **Unit (`tests/unit/`)**: Provide unit tests for every public function, CLI script behavior, and schema/contract. Keep completely isolated; use local resources and per-test temporary directories (`tmp_path`, `BATS_TEST_TMPDIR`, `fs.mkdtemp`).
  - **Integration (`tests/integration/`)**: Verify real interactions between components (config loading, pipelines, DB/API clients, filesystem/subprocess flows). Each test must remain isolated and clean up its own artifacts/tables/state.
  - **E2E (`tests/e2e/`)**: Verify full deployed or end-to-end execution (CLI artifact generation, container stacks, remote jobs, or browser flows with Playwright) with explicit timeouts and lifecycle teardown.
- **Specialized (Quality Characteristics & Release Gates)** — add only the suites relevant to the system's risk profile: `smoke/`, `regression/`, `contract/`, `performance/`, `security/`, and `resilience/`.
- **Scoped configs/inputs**: Test configs and sample inputs belong to the test tier and module that consume them. Name each config file or folder after its consuming test file (e.g., `test_shallow.py` → `config/test_shallow/`, `deploy.bats` → `config/deploy/`).

## Core Test Rules

1. **Three-step GIVEN / WHEN / THEN layout**: Separate setup, execution, and assertion with blank lines and language-appropriate `# GIVEN` / `// GIVEN` / `-- GIVEN` comments.
1. **Substitution vs. Call-Contract Spying (strict rule)**:
   - **Swap something out** (function, command on `PATH`, attribute, env var) → use lightweight local fakes or framework-native substitution (`monkeypatch`, `PATH` shims, loader module mocks, `page.route()`, DI).
   - **Observe or assert how a dependency was called** (call count, exact arguments) → use an explicit spy/mock utility (`mocker`, `mock.fn()`, `page.waitForRequest()`, call-log shim, `Should -Invoke`).
1. **Logical grouping**: Group related tests by target unit (`Test<FunctionName>` classes in Python, `describe(...)` in `node:test`/Pester, `test.describe(...)` in Playwright, one `.bats` file per script/module in Bash).
1. **Outcome-oriented descriptions**: Every test name/docstring describes the *expected outcome* (e.g., `"An invalid source_state value should raise a ValidationError"` or `"exits non-zero when config file is missing"`), not implementation mechanics.
1. **Parametrized / table-driven matrices**: Drive multiple valid input/output pairs and invalid-input matrices from data tables (`@pytest.mark.parametrize`, a `for...of` loop over a case table in `node:test` and Playwright, Bats loops/helpers, Go table tests) rather than duplicating test bodies.
1. **Explicit error & failure assertions**: Always assert both the failure mode (exception type, non-zero exit code, SQL error) and matching error message/output.
1. **Environment guards**: Skip a test only when it needs an external resource that CI does not provide by design (e.g., a paid third-party API), always with a clear skip reason. If CI is set up to provide the resource (e.g., a test database) and it is missing, fail instead of skipping.
1. **Deterministic assertions**: Tolerate zero nondeterminism on deterministic paths; bound stochastic paths with explicit thresholds.
1. **Deterministic teardown**: Always wrap external side effects (temp dirs, DB tables/rows, containers, remote artifacts) in guaranteed cleanup hooks (`try/yield/finally`, `teardown()`, `afterEach`/`afterAll`, Playwright fixtures with `use()`, transaction `ROLLBACK`).

## References & Templates

- Cross-language framework patterns (TS/JS `node:test` and Playwright, SQL pgTAP, PowerShell/Batch Pester): [Language Framework Patterns](./references/language-frameworks.md)
- Python (`pytest`) detailed fixture, `monkeypatch`, `mocker`, and E2E patterns: [Pytest Patterns](./references/pytest-patterns.md)
- Bash (`bats`) detailed `setup`/`teardown`, `PATH` shims, and assertion patterns: [Bats Patterns](./references/bats-patterns.md)
- Python unit test starter template: [Unit Test Template (Python)](./assets/test_unit_template.py)
- Python integration `conftest.py` cleanup template: [Conftest Template (Python)](./assets/conftest_template.py)
- Bash unit test starter template: [Unit Test Template (Bats)](./assets/test_unit_template.bats)
