# Fixture and Mocking Patterns

## 1. `monkeypatch` for Substitution (Preferred Default)

Use `monkeypatch.setattr` with small local fakes to capture inputs and return deterministic outputs without `unittest.mock.patch`:

```python
def test_builds_experiment_url(
    self,
    monkeypatch: pytest.MonkeyPatch,
    raw_model_id: str,
    host: str,
) -> None:
    """The experiment URL should be formatted without duplicate slashes."""
    # GIVEN credentials and a logged model in experiment 42
    captured: dict[str, str] = {}

    def fake_host_creds(server_uri: str | None = None) -> HostCreds:
        captured["server_uri"] = server_uri or ""
        return HostCreds(host=host)

    monkeypatch.setattr(target_module, "get_host_creds", fake_host_creds)

    # WHEN retrieving the experiment URL
    url = get_experiment_url(raw_model_id)

    # THEN the URL is normalized and credentials were queried
    assert url == "https://example.net/ml/experiments/42"
    assert captured["server_uri"] == ""
```

## 2. `mocker` Only When Asserting Call Contracts

Reach for `mocker` (`pytest-mock`) only when the test must assert call counts or exact call arguments:

```python
def test_retries_transient_failure(self, mocker: MockerFixture) -> None:
    """The client should be called twice when the first attempt fails."""
    # GIVEN a dependency that fails once and then succeeds
    call_spy = mocker.Mock(side_effect=[RuntimeError("timeout"), {"ok": True}])

    # WHEN invoking the retry wrapper
    result = invoke_with_retry(call_spy, max_attempts=3)

    # THEN the call succeeds on the second attempt
    assert result == {"ok": True}
    assert call_spy.call_count == 2
```

## 3. Parametrized Schema Validation Matrix

Pair a valid-instantiation matrix with an invalid-input `pytest.raises(ValidationError)` matrix:

```python
class TestServiceConfig:
    """Tests for the ServiceConfig Pydantic model."""

    @pytest.mark.parametrize(
        ("payload", "expected_mode"),
        [
            ({"mode": "fast", "retries": 3}, "fast"),
            ({"mode": "strict", "retries": 1}, "strict"),
        ],
    )
    def test_valid_instantiation(self, payload: dict, expected_mode: str) -> None:
        """A valid payload should instantiate ServiceConfig with expected values."""
        # GIVEN a valid configuration payload

        # WHEN instantiating the schema
        config = ServiceConfig(**payload)

        # THEN fields match the expected values
        assert config.mode == expected_mode

    @pytest.mark.parametrize("invalid_mode", ["", "FAST", "unknown"])
    def test_invalid_mode_raises(self, invalid_mode: str) -> None:
        """An invalid mode value should raise a ValidationError."""
        # GIVEN an unsupported mode value

        # WHEN / THEN instantiating ServiceConfig raises ValidationError
        with pytest.raises(ValidationError):
            ServiceConfig(mode=invalid_mode, retries=3)
```

## 4. Integration Cleanup Fixture (`try / yield / finally`)

Always wrap external side effects (tables, files, remote artifacts) in `try / yield / finally` so teardown runs even on test failure.

## 5. E2E Resource Lifecycle (`@contextmanager`)

For deployed jobs or long-running external processes in `tests/e2e/`, wrap trigger + wait + teardown in a `@contextmanager` with an explicit `timeout`:

```python
@contextmanager
def job_run(
    client: WorkspaceClient, job_name: str, params: dict
) -> Generator[Run, None, None]:
    """Trigger the deployed job once and wait for a terminal state."""
    job_id = resolve_job_id(client, job_name)
    waiter = client.jobs.run_now(job_id=job_id, job_parameters=params)
    run = waiter.result(timeout=datetime.timedelta(minutes=15))

    try:
        yield run
    finally:
        cleanup_test_artifacts(job_name)
```
