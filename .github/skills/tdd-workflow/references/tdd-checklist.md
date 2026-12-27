# TDD Phase Gate Checklist

Verify each gate before moving to the next phase.

## Gate 0: Contract Ready

- [ ] Public function, script, or API signatures and types/contracts are defined.
- [ ] Configurable parameters live in external config files/schemas (no magic constants in code).
- [ ] Error/failure conditions (exceptions, exit codes, status codes, or SQL errors) are decided.
- [ ] Required **Core** (`unit`, `integration`, `e2e`) and applicable **Specialized** suites (`smoke`, `regression`, `contract`, `performance`, `security`, `resilience`) are identified.

## Gate 1: RED Verified

- [ ] Test lives in the mirrored path under `tests/unit/`, `tests/integration/`, `tests/e2e/`, or the chosen specialized suite.
- [ ] Test uses `GIVEN / WHEN / THEN` sections separated by blank lines.
- [ ] Test uses lightweight substitution (fakes/shims/stubs) for replacing dependencies and explicit spies/mocks only when asserting call interactions (see `testing-standards`).
- [ ] Target test runner was executed and failed for the exact behavioral reason expected.

## Gate 2: GREEN Verified

- [ ] Implementation is minimal, readable, and follows target-language typing/style rules.
- [ ] Side effects (I/O, logging, external calls) are isolated at the edges.
- [ ] Targeted test passes with exit code 0.

## Gate 3: REFACTOR Verified

- [ ] Related tests are logically grouped and use table-driven / parametrized matrices for multi-case inputs.
- [ ] Documentation/docstrings and formatting conform to repository standards.
- [ ] Zero dead code, unused imports, or hardcoded paths/secrets remain.
- [ ] Full relevant test suite, linter/formatter, and static/type checker pass.
