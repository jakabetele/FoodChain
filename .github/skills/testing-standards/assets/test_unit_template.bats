#!/usr/bin/env bats
# Unit tests for <target_script>.sh

setup() {
  PROJECT_ROOT="$(cd "${BATS_TEST_DIRNAME}/../../.." && pwd)"
  SHIM_DIR="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${SHIM_DIR}"
  ORIGINAL_PATH="${PATH}"
  export PATH="${SHIM_DIR}:${PATH}"
}

teardown() {
  export PATH="${ORIGINAL_PATH}"
}

@test "returns normalized output for valid input" {
  # GIVEN a valid raw input string
  local raw_input="  alpha  "

  # WHEN running the target script
  run "${PROJECT_ROOT}/scripts/example.sh" "${raw_input}"

  # THEN it exits 0 and prints the normalized value
  [ "${status}" -eq 0 ]
  [ "${output}" = "ALPHA" ]
}

@test "exits non-zero with descriptive error for empty input" {
  # GIVEN an empty input string

  # WHEN running the target script
  run "${PROJECT_ROOT}/scripts/example.sh" "   "

  # THEN it fails with a clear validation message
  [ "${status}" -ne 0 ]
  [[ "${output}" == *"must not be empty"* ]]
}
