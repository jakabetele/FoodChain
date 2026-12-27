# Architecture & Implementation Patterns

## 1. Layered Package Layout (Large Modules)

When a package grows beyond a few files, separate concerns cleanly by responsibility:

```text
src/<package>/
├── config/
│   └── yaml/             # Runtime configs only; test configs live under tests/
├── schema/               # Pydantic BaseModel contracts only (empty __init__.py)
├── operation/            # preprocessing.py, processing.py, postprocessing.py, external clients
├── steps/                # Composable pipeline stages
├── messages/             # Message/payload conversion catalogs
├── network/              # Optional agent/LLM/tool/schema sub-layers
├── utils/                # Stateless helpers & data preparation
└── main.py               # CLI / entry-point orchestrator
```

## 2. Procedural `run(...)` Orchestrator

Keep entry points and pipeline stages as explicit, typed `run(...)` functions that receive validated config objects and external sessions from the caller (dependency injection for testability):

```python
def run(
    save_path: Path,
    config_obj: PipelineConfig,
    input_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Run the processing pipeline using the validated configuration.

    Args:
        save_path (Path): Directory path where output artifacts are saved.
        config_obj (PipelineConfig): Validated pipeline configuration model.
        input_df (pd.DataFrame): Input records to process.

    Returns:
        pd.DataFrame: Processed results DataFrame.
    """
    ...
```

## 3. Dispatch / Conversion Catalog Pattern

Prefer a `dict[type, Callable]` lookup table over `if/elif isinstance(...)` chains:

```python
from collections.abc import Callable
from typing import Any

CONVERSION_CATALOG: dict[type, Callable[[Any], dict[str, Any]]] = {
    dict: lambda x: x,
}


def cast_to_dict(payload: Any) -> dict[str, Any]:
    """
    Convert a supported payload object into a plain dictionary.

    Args:
        payload (Any): Input object to convert via the conversion catalog.

    Returns:
        dict[str, Any]: Converted dictionary representation.
    """
    converter = CONVERSION_CATALOG.get(type(payload))
    if converter is None:
        raise ValueError(
            f"Unsupported payload type '{type(payload).__name__}' could not be converted."
        )
    return converter(payload)
```

## 4. Fail-Fast Input Validators & Context Re-Raising

```python
def _non_empty(value: str) -> str:
    """
    Ensure that a string value is not empty or whitespace.

    Args:
        value (str): Raw string input to validate.

    Returns:
        str: Trimmed non-empty string.
    """
    if not value.strip():
        raise ValueError("Value must not be empty.")
    return value.strip()
```

When wrapping external calls, preserve the original traceback with `from e`:

```python
try:
    token = fetch_token()
except Exception as e:
    raise RuntimeError(f"Error at fetch_token(): got\n{e}") from e
```

## 5. Bounded Retry Loop with Logging

For unreliable external APIs/endpoints, use bounded attempts with structured attempt logging and execution timing rather than silent retries or infinite loops.
