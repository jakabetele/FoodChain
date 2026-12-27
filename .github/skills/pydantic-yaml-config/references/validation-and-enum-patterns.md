# Validation and Enum Patterns

## 1. Content Validation with `@field_validator`

Always stack `@field_validator(...)` above `@classmethod`, type both `value` and return type, and raise `ValueError` with an explicit rule message:

```python
from pydantic import BaseModel, field_validator


class EndpointConfig(BaseModel):
    """Configuration for a remote HTTPS service endpoint."""

    host_url: str
    endpoint_id: str | None = None
    timeout_seconds: int = 30

    @field_validator("host_url")
    @classmethod
    def validate_host_url(cls, value: str) -> str:
        """
        Validate that the host URL uses the HTTPS scheme.

        Args:
            value (str): The host URL to validate.

        Returns:
            str: The validated HTTPS host URL.
        """
        if not value.startswith("https://"):
            raise ValueError("'host_url' MUST start with 'https://'.")
        return value.rstrip("/")

    @field_validator("endpoint_id")
    @classmethod
    def normalize_none_string(cls, value: str | None) -> str | None:
        """
        Normalize literal 'None' strings from YAML into Python None.

        Args:
            value (str | None): Raw endpoint identifier from YAML.

        Returns:
            str | None: Normalized endpoint identifier or None.
        """
        if isinstance(value, str) and value == "None":
            return None
        return value
```

## 2. Deterministic `StrEnum` for Classification & Taxonomies

Use `StrEnum` to constrain finite sets of values (LLM evaluations, AST element roles, status codes):

```python
from enum import StrEnum
from pydantic import BaseModel, Field


class EvaluationStatus(StrEnum):
    """Strict classification labels for deterministic evaluation."""

    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    CONTEXT_MISMATCH = "CONTEXT_MISMATCH"
    MISSING = "MISSING"


class EvaluationResult(BaseModel):
    """Structured output contract for an evaluation step."""

    status: EvaluationStatus = Field(
        description="Deterministic classification label for the evaluated answer."
    )
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized confidence or overlap score between 0.0 and 1.0.",
    )
```

## 3. Nested Config Composition & Loading

Compose domain configs from reusable sub-models (e.g., `UnityCatalogConfig` inside `UpsertTableFromDf`, `EndpointConfig` inside `PipelineConfig`) and load at the application entry point:

```python
from pathlib import Path
import yaml


def load_config(config_path: Path) -> EndpointConfig:
    """
    Load and validate an EndpointConfig from a YAML file.

    Args:
        config_path (Path): Path to the YAML configuration file.

    Returns:
        EndpointConfig: Validated endpoint configuration model.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: '{config_path}'.")
    raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return EndpointConfig(**raw_data)
```
