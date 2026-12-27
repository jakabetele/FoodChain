# Bats Patterns (Bash / POSIX Shell)

Use **Bats** (`bats-core`) with `bats-support`, `bats-assert`, and `bats-file` when available, or plain Bash assertions if zero-dependency execution is required.

## 1. Test Isolation with `setup()` and `teardown()`

Use `BATS_TEST_TMPDIR` (automatically created and cleaned per test by `bats-core`) for temporary files, configs, and shim binaries. Always release external side effects in `teardown()`.

```bash
setup() {
  PROJECT_ROOT="$(cd "${BATS_TEST_DIRNAME}/../../.." && pwd)"
  SHIM_DIR="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${SHIM_DIR}"
  ORIGINAL_PATH="${PATH}"
  export PATH="${SHIM_DIR}:${PATH}"
}

teardown() {
  export PATH="${ORIGINAL_PATH}"
  # Clean up any external resources created by integration/e2e tests here.
}
```

## 2. Substitution via `PATH` Shims or Function Overrides (Preferred Default)

To swap out an external CLI (`curl`, `docker`, `git`, `jq`) without touching global state, place an executable shim script in `${BATS_TEST_TMPDIR}/bin` ahead of `PATH`:

```bash
@test "returns normalized version string from remote tag" {
  # GIVEN a stubbed git binary returning a known tag
  cat <<'EOF' > "${SHIM_DIR}/git"
#!/usr/bin/env bash
echo "v1.4.2"
EOF
  chmod +x "${SHIM_DIR}/git"

  # WHEN running the version script
  run "${PROJECT_ROOT}/scripts/get_version.sh"

  # THEN it exits 0 and strips the leading v
  [ "${status}" -eq 0 ]
  [ "${output}" = "1.4.2" ]
}
```

For sourced library functions (`source "${PROJECT_ROOT}/scripts/lib/utils.sh"`), override the dependency function directly in the test body; Bats runs each `@test` in its own subshell so overrides never leak.

## 3. Call-Contract Spying with a Call-Log Shim

When you must verify exact arguments or invocation count, record calls to a file inside `${BATS_TEST_TMPDIR}`:

```bash
@test "retries transient upload failure twice before succeeding" {
  # GIVEN a spy shim that logs invocations and fails on the first call
  CALL_LOG="${BATS_TEST_TMPDIR}/calls.log"
  cat <<EOF > "${SHIM_DIR}/uploader"
#!/usr/bin/env bash
echo "\$*" >> "${CALL_LOG}"
count=\$(wc -l < "${CALL_LOG}")
if [ "\${count}" -eq 1 ]; then
  echo "transient timeout" >&2
  exit 1
fi
echo "ok"
EOF
  chmod +x "${SHIM_DIR}/uploader"

  # WHEN invoking the retry wrapper
  run "${PROJECT_ROOT}/scripts/upload_with_retry.sh" "artifact.tar.gz"

  # THEN it succeeds on the second attempt with the expected argument
  [ "${status}" -eq 0 ]
  [ "$(wc -l < "${CALL_LOG}")" -eq 2 ]
  grep -qx "artifact.tar.gz" "${CALL_LOG}"
}
```

## 4. Explicit Failure & Error Message Assertions

Always assert both a non-zero exit code (`[ "${status}" -ne 0 ]` or exact code) and the error message in `${output}`:

```bash
@test "exits non-zero with clear error when config file is missing" {
  # GIVEN a path to a nonexistent config file
  local missing_cfg="${BATS_TEST_TMPDIR}/missing.yaml"

  # WHEN invoking the script with the missing config
  run "${PROJECT_ROOT}/scripts/run_pipeline.sh" --config "${missing_cfg}"

  # THEN it fails and reports the missing file
  [ "${status}" -ne 0 ]
  [[ "${output}" == *"config file not found"* ]]
}
```

## 5. CI Environment Guards

Use Bats' built-in `skip` when an integration or E2E dependency is unreachable in CI:

```bash
@test "pushes image to private registry" {
  if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
    skip "Private registry is unreachable from GitHub Actions"
  fi

  # GIVEN / WHEN / THEN ...
}
```
